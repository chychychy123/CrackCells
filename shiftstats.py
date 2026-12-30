"""Per-image segmentation statistics for probability maps strictly above 0.5.

Only NumPy is required. Run "python shiftstats.py" for synthetic checks.
The Zhang-Suen neighborhood rules, zero exterior and clDice conventions
follow CrackCells/review17/metrics17.py. For pooled precision and recall as
in that script, sum TP, FP and FN across images before computing the ratios.
"""
import numpy as np


def _deletion_tables():
    # Bits 0..7 run clockwise from north to northwest.
    ring = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(bool)
    count = ring.sum(axis=1)
    starts = (~ring & np.roll(ring, -1, axis=1)).sum(axis=1)
    candidate = (count >= 2) & (count <= 6) & (starts == 1)
    n, e, s, w = ring[:, ::2].T
    return (candidate & ~(e & s & (n | w)),
            candidate & ~(n & w & (e | s)))


_DELETE = _deletion_tables()


def _skeleton(mask):
    """Thin an N,H,W boolean batch, removing each substep's pixels together."""
    padded = np.zeros((mask.shape[0], mask.shape[1]+2, mask.shape[2]+2), dtype=bool)
    padded[:, 1:-1, 1:-1] = mask
    stride = padded.shape[2]
    steps = (-stride, 1-stride, 1, 1+stride, stride, stride-1, -1, -stride-1)
    pixels = padded.ravel().view(np.uint8)
    live = np.flatnonzero(pixels)
    # Compute neighborhoods once. Each removal then clears only eight bits.
    # Codes of dead pixels and the zero border are never looked up.
    codes = np.zeros_like(pixels)
    neighborhood = pixels[live + steps[0]]
    for bit, step in enumerate(steps[1:], 1):
        neighborhood |= pixels[live + step] << bit
    codes[live] = neighborhood
    while live.size:
        before = live.size
        for table in _DELETE:
            drop = table[codes[live]]
            gone = live[drop]
            if not gone.size:
                continue
            live = live[~drop]
            pixels[gone] = 0
            for bit, step in enumerate(steps):
                # For each fixed direction the destination indices are unique.
                codes[gone - step] &= 255 ^ (1 << bit)
        if live.size == before:
            break
    return padded[:, 1:-1, 1:-1]


def _ratio(numer, denom):
    return np.divide(numer, denom, out=np.zeros_like(numer), where=denom != 0)


def _count(mask):
    return np.count_nonzero(mask, axis=(1, 2)).astype(np.float64)


def describe(prob, y):
    """Return N float64 values per key for matching N,H,W probability and GT arrays.

    Inputs are float32 probabilities and boolean ground truth. P and R use zero
    for an undefined denominator. F1 and clDice are one for two empty masks
    and zero if only one is empty. clDice combines the fraction of predicted
    skeleton inside GT and the fraction of GT skeleton inside the prediction.
    An empty skeleton contributes a zero fraction unless both masks are empty.
    Length counts skeleton pixels. Width is predicted area / max(1, length)
    in pixels, a proxy that equals zero for an empty prediction.
    """
    prob, y = np.asarray(prob), np.asarray(y)
    if prob.ndim != 3 or prob.shape != y.shape or min(prob.shape[1:]) == 0:
        raise ValueError("expected matching N,H,W masks with positive H,W")
    if y.dtype != np.bool_:
        raise TypeError("ground truth must be boolean")
    n = len(y)
    keys = ("F1", "P", "R", "clDice", "width", "TP", "FP", "FN",
            "pred_area", "pred_length", "gt_length")
    out = {key: np.empty(n, dtype=np.float64) for key in keys}
    # Cap temporary memory independently of N, even for a large shifted stack.
    block = max(1, 1_048_576 // (y.shape[1] * y.shape[2]))
    for start in range(0, n, block):
        i = slice(start, start + block)
        p, g = prob[i] > 0.5, y[i]
        tp, area, gt_area = _count(p & g), _count(p), _count(g)
        empty = area + gt_area == 0
        ps, gs = _skeleton(p), _skeleton(g)
        pl, gl = _count(ps), _count(gs)
        top_p = _ratio(_count(ps & g), pl)
        top_r = _ratio(_count(gs & p), gl)
        out["F1"][i] = np.where(empty, 1., _ratio(2*tp, area + gt_area))
        out["P"][i] = _ratio(tp, area)
        out["R"][i] = _ratio(tp, gt_area)
        out["clDice"][i] = np.where(empty, 1., _ratio(2*top_p*top_r, top_p + top_r))
        out["width"][i] = area / np.maximum(pl, 1)
        out["TP"][i], out["FP"][i], out["FN"][i] = tp, area - tp, gt_area - tp
        out["pred_area"][i], out["pred_length"][i], out["gt_length"][i] = area, pl, gl
    return out


def _self_test():
    y = np.zeros((6, 8, 8), dtype=bool)
    y[1:4, 0, :] = True
    y[5, 3:5, 3:5] = True
    prob = y.astype(np.float32)
    prob[2, 0, 4:] = 0.5
    prob[3] = 0.
    prob[4, :, 0] = 1.
    stats = describe(prob, y)
    assert all(v.shape == (6,) and v.dtype == np.float64 for v in stats.values())
    np.testing.assert_array_equal(stats["P"], [0, 1, 1, 0, 0, 1])
    np.testing.assert_array_equal(stats["R"], [0, 1, 0.5, 0, 0, 1])
    np.testing.assert_array_equal(stats["F1"], [1, 1, 2/3, 0, 0, 1])
    # The simultaneous first substep erases a solid 2x2 square entirely.
    np.testing.assert_array_equal(stats["clDice"], [1, 1, 2/3, 0, 0, 0])
    np.testing.assert_array_equal(stats["width"], [0, 1, 1, 0, 1, 4])
    np.testing.assert_array_equal(stats["pred_length"], [0, 8, 4, 0, 8, 0])
    np.testing.assert_array_equal(stats["gt_length"], [0, 8, 8, 8, 0, 0])
    print("shiftstats synthetic checks passed")


if __name__ == "__main__":
    _self_test()
