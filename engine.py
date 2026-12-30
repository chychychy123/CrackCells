"""Common numerical setup, paired sampling and portable checkpoints."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from model import Net, evidence
from objectives import MODES


def setup(device, fp32=False):
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device cpu for a CPU check.")
    if device.type == "cuda" and not fp32 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU needs --fp32. Paper runs used CUDA BF16.")
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return device


def amp(device, fp32):
    return torch.autocast(device.type, dtype=torch.bfloat16,
                          enabled=device.type == "cuda" and not fp32)


def schedule(n, seed, steps, batch):
    rng = np.random.default_rng(seed)
    order = np.concatenate([rng.permutation(n) for _ in range(math.ceil(steps * batch / n))])
    order = order[:steps * batch].reshape(steps, batch)
    return order, rng.integers(8, size=order.shape)


def initial_hash(model):
    sha = hashlib.sha256()
    for k, v in model.state_dict().items():
        if not k.startswith("support."):
            sha.update(v.cpu().numpy().tobytes())
    return sha.hexdigest()


def write(path, obj):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def restore(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    method = ck["config"]["method"]
    # Product is the sole readout that requires q at inference.
    net = Net(MODES[method] if method == "product" else 0)
    state = ck["weights"]
    if method != "product":
        state = {k: v for k, v in state.items() if not k.startswith("support.")}
    net.load_state_dict(state, strict=True)
    return net.eval().to(device, memory_format=torch.channels_last), ck["config"], ck["step"]


@torch.inference_mode()
def predict(net, x, device, fp32, batch=16):
    net.eval()
    parts = []
    for start in range(0, len(x), batch):
        t = torch.from_numpy(x[start:start+batch]).to(device).float().unsqueeze(1) / 255
        t = evidence(t, 0).contiguous(memory_format=torch.channels_last)
        with amp(device, fp32):
            logits = net(t)[0]
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite prediction")
        parts.append(logits.float().sigmoid()[:, 0].cpu().numpy())
    return np.concatenate(parts)


def f1(prob, y):
    hard = prob > .5
    den = hard.sum((1, 2)) + y.sum((1, 2))
    return np.divide(2 * (hard & y).sum((1, 2)), den,
                     out=np.ones(len(y)), where=den != 0).mean()
