"""Balanced random draws shared by create-dataset (negatives) and training (the per-station cap)."""

import numpy as np


def balanced_draw(rng, items, bins, n):
    """``n`` of ``items`` spread as evenly as possible over their ``bins`` (one int per item).

    Water-filling: every bin with items gets the same number, a bin with too few gives all it
    has and its unused share is spread over the others, and the remainder of the division goes
    to randomly chosen bins that still have items. Within a bin the items are chosen at random.
    Returns all ``items`` if there are at most ``n``."""
    items = np.asarray(items)
    if len(items) <= n:
        return items
    ub, inv, sizes = np.unique(bins, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    # the largest level L with sum(min(size, L)) <= n (sum(min(size, L)) only changes slope at
    # the bin sizes, so try those, then step up evenly over the bins still above L)
    L = 0
    for lev in np.unique(sizes):
        if np.minimum(sizes, lev).sum() > n:
            break
        L = int(lev)
    above = int((sizes > L).sum())
    if above:
        L += (n - int(np.minimum(sizes, L).sum())) // above
    take = np.minimum(sizes, L)
    left = n - int(take.sum())
    if left:   # the remainder: one more each for randomly chosen bins with items left
        spare = np.flatnonzero(take < sizes)
        take[rng.choice(spare, size=left, replace=False)] += 1
    picked = [rng.choice(items[inv == g], size=int(take[g]), replace=False)
              for g in range(len(ub)) if take[g]]
    return np.concatenate(picked)
