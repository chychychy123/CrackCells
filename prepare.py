"""Build the exact three paper partitions from the extracted public packages."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
SIZES = {"DeepCrack": (240, 60, 237), "CrackForest": (75, 19, 24),
         "CrackTree260": (168, 42, 50)}
PARTS = ("train", "val", "test")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def build(ds, data, cache):
    source = ROOT / "splits" / (ds + ".csv")
    with source.open(newline="", encoding="utf8") as f:
        records = list(csv.DictReader(f))
    counts = tuple(sum(r["split"] == part for r in records) for part in PARTS)
    if counts != SIZES[ds] or len({r["id"] for r in records}) != sum(counts):
        raise ValueError(f"Invalid split manifest for {ds}")
    arrays = {"image": [], "mask": []}
    all_hashes = {k: set() for k in PARTS}
    for row in records:
        for key, filt, tag in (("image", Image.Resampling.BILINEAR, "x224_sha256"),
                               ("mask", Image.Resampling.NEAREST, "y224_sha256")):
            path = data / row[key]
            if not path.is_file():
                raise FileNotFoundError(f"Expected {path}. See the layout in README.md.")
            if sha(path.read_bytes()) != row[key + "_sha256"]:
                raise ValueError(f"Source differs from the paper release: {path}")
            with Image.open(path) as im:
                arr = np.array(im.convert("L").resize((224, 224), filt))
            if key == "mask":
                arr = arr > 127
            digest = sha(arr.tobytes())
            if row[tag] and row[tag] != digest:
                raise ValueError(f"Resized pixels differ: {path}. Check Pillow and JPEG codec.")
            if key == "image":
                all_hashes[row["split"]].add(digest)
            arrays[key].append(arr)
    if any(all_hashes[a] & all_hashes[b] for a in PARTS for b in PARTS if a != b):
        raise ValueError("Identical resized input in different partitions")
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / (ds + ".npz")
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, x=np.stack(arrays["image"]), y=np.stack(arrays["mask"]),
                        ids=[r["id"] for r in records], split=[r["split"] for r in records],
                        manifest=sha(source.read_bytes()))
    temp.replace(path)
    print(ds, dict(zip(PARTS, counts)), path, flush=True)


def read(ds, cache, part):
    with np.load(cache / (ds + ".npz"), allow_pickle=False) as a:
        if str(a["manifest"]) != sha((ROOT / "splits" / (ds + ".csv")).read_bytes()):
            raise ValueError("Split manifest changed. Rebuild the cache.")
        keep = a["split"] == part
        if keep.sum() != SIZES[ds][PARTS.index(part)]:
            raise ValueError("Unexpected split length")
        return a["x"][keep], a["y"][keep], a["ids"][keep]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--dataset", choices=list(SIZES) + ["all"], default="all")
    args = parser.parse_args()
    for dataset in (SIZES if args.dataset == "all" else [args.dataset]):
        build(dataset, args.data, args.cache)
