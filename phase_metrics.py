"""Counting-grid analysis from the archived validation scorer."""
import numpy as np

def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def occupancy(y, size, r, c):
    n, h, w = y.shape
    top, left = (-r) % size, (-c) % size
    z = np.pad(y, ((0, 0), (top, (-h-top) % size), (left, (-w-left) % size)))
    cells = z.reshape(n, z.shape[1]//size, size, z.shape[2]//size, size).any((2, 4))
    return cells.repeat(size, 1).repeat(size, 2)[:, top:top+h, left:left+w]


def histogram(labels, n, size, values=None):
    """Preserve original order of accumulation by image for exact replay."""
    width = (size - 1) * 2
    bins = np.stack([np.bincount(k, weights=values, minlength=n*width).reshape(n, size-1, 2)
                     for k in labels], axis=1)
    totals = bins.sum(-1)
    require(np.allclose(totals, totals[:, :1], rtol=1e-12, atol=1e-9), "phase marginal mismatch")
    return bins


class PhaseLabels:
    """Keep one bit per near pixel per offset. Decode one offset at a time."""

    def __init__(self, code):
        self.code = code
        self.empty = []

    def __iter__(self):
        for bits in self.empty:
            yield self.code + np.unpackbits(bits, count=len(self.code))


def groups(y, size):
    """Pooled weights over all background distances 1 through size-1."""
    reached = y
    d = np.zeros(y.shape, np.uint8)
    for k in range(1, size):
        v = reached.copy()
        v[:, 1:] |= reached[:, :-1]
        v[:, :-1] |= reached[:, 1:]
        b = v.copy()
        b[:, :, 1:] |= v[:, :, :-1]
        b[:, :, :-1] |= v[:, :, 1:]
        d[b & ~reached] = k
        reached = b
    near = np.flatnonzero(d)
    image = near // (y.shape[1]*y.shape[2])
    dist = d.ravel()[near]
    code = 2 * ((size - 1)*image + dist - 1)
    labels = PhaseLabels(code)
    for r, c in np.ndindex(size, size):
        occ = occupancy(y, size, r, c)
        require(occ[y].all() and not (occ & ~reached).any(), "occupancy outside distance band")
        labels.empty.append(np.packbits(~occ.ravel()[near]))
    pop = histogram(labels, len(y), size).sum(0)
    require(pop.min() > 0, "empty pooled occupancy or distance group")
    weights = np.bincount(dist, minlength=size)[1:] / len(near)
    return near, labels, pop, weights


def midranks(p, y, near):
    """P(positive score < background score) plus half the tied fraction."""
    rr = np.empty(len(near), np.float64)
    bounds = np.searchsorted(near, np.arange(len(p)+1) * p[0].size)
    s = p.ravel()[near]
    for i, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
        pos = np.sort(p[i, y[i]])
        ss = s[lo:hi]
        rr[lo:hi] = (pos.searchsorted(ss, "left") + pos.searchsorted(ss, "right"))/(2*len(pos))
    return rr


def matched(p, y, near, target):
    if target == 0:
        return np.zeros(len(near), dtype=bool), None, 0
    positives = p[y]
    require(0 < target <= len(positives), "invalid Base TP count")
    # The target-th largest pooled positive score, including every tie.
    cutoff = np.partition(positives, -target)[-target]
    actual = int((positives >= cutoff).sum())
    require((positives > cutoff).sum() < target <= actual, "threshold tie mismatch")
    return p.ravel()[near] >= cutoff, float(cutoff), actual


def arm_bins(p, y, size, near, labels, target):
    bins = {"R": histogram(labels, len(y), size, midranks(p, y, near)).sum(0)}
    cutoff = actual = None
    if target is not None:
        hit, cutoff, actual = matched(p, y, near, target)
        bins["T"] = histogram((k[hit] for k in labels), len(y), size).sum(0)
    return bins, cutoff, actual


def contrast(j, d, pop, weights):
    rate = (j - d) / pop
    side = (rate * weights[:, None]).sum(-2) * 100
    return side[:, 0] - side[:, 1], side


def coord(rc):
    return f"{rc[0]},{rc[1]}"


def minima(v, size):
    return "|".join(coord(divmod(int(i), size)) for i in np.flatnonzero(v == v.min()))


def summary(v0, v2, size, other):
    j = other[0]*size + other[1]
    g0, g2 = v0[0] - v0[j], v2[j] - v2[0]
    return dict(G0=g0, G2=g2, H=(g0+g2)/2, min0=minima(v0, size), min2=minima(v2, size),
                min0_pp=v0.min(), min2_pp=v2.min(),
                strict0=int(v0[0] < v0[1:].min()), strict2=int(v2[j] < np.delete(v2, j).min()))


def validation_scores(p, y):
    """Macro F1 at >0.5, pooled AP with ties and no interpolation."""
    mask = p > .5
    tp = (mask & y).sum((1, 2))
    f1 = (2*tp/(mask.sum((1, 2)) + y.sum((1, 2)))).mean()
    levels, count = np.unique(p[y], return_counts=True)
    at_least = np.cumsum(count[::-1])[::-1]
    offered = p.size - np.searchsorted(np.sort(p.ravel()), levels, side="left")
    ap = np.dot(count.astype(float), at_least / offered) / at_least[0]
    return f1, ap


