"""Single-image prediction at the paper resolution. No training data required."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from engine import predict, restore, setup


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--fp32", action="store_true")
    a = p.parse_args()
    device = setup(a.device, a.fp32)
    model, cfg, _ = restore(a.checkpoint, device)
    with Image.open(a.image) as im:
        x = np.array(im.convert("L").resize((224,224), Image.Resampling.BILINEAR))
    prob = predict(model, x[None], device, a.fp32 or cfg["fp32"])[0]
    a.out.mkdir(parents=True, exist_ok=False)
    np.save(a.out / "prob.npy", prob)
    Image.fromarray((prob > .5).astype("uint8") * 255).save(a.out/"mask.png")


if __name__ == "__main__":
    main()
