"""Turn pairwise probabilities into consistent entity groups.

Plain connected components (CC) over edges p >= t chains: one false link between two big
clusters merges both. We use *constrained greedy agglomeration*: process edges by
descending probability and merge two clusters only if
  (a) no known cross pair is a confident non-match (veto), and
  (b) the mean probability over all known cross pairs stays above `avg`.
Merges refused by (a)/(b) are returned as conflicts and go to the review queue.
"""
from __future__ import annotations

import numpy as np


class UnionFind:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, x):
        p = self.p
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x


def connected_components(n: int, a: np.ndarray, b: np.ndarray, p: np.ndarray, link: float) -> np.ndarray:
    uf = UnionFind(n)
    m = p >= link
    for x, y in zip(a[m], b[m]):
        rx, ry = uf.find(x), uf.find(y)
        if rx != ry:
            uf.p[rx] = ry
    return np.array([uf.find(i) for i in range(n)])


def constrained_clusters(n: int, a: np.ndarray, b: np.ndarray, p: np.ndarray, link: float = 0.5,
                         veto: float = 0.03, avg: float = 0.5, return_conflicts: bool = False):
    """Return cluster label per node (and the list of blocked merges)."""
    adj: dict[int, dict[int, float]] = {}
    for x, y, q in zip(a.tolist(), b.tolist(), p.tolist()):
        adj.setdefault(x, {})[y] = q
        adj.setdefault(y, {})[x] = q
    label = list(range(n))                       # cluster id per node
    members: dict[int, list[int]] = {i: [i] for i in range(n)}
    order = np.argsort(-p, kind="stable")
    conflicts = []
    for k in order:
        q = p[k]
        if q < link:
            break
        x, y = int(a[k]), int(b[k])
        cx, cy = label[x], label[y]
        if cx == cy:
            continue
        small, big = (cx, cy) if len(members[cx]) <= len(members[cy]) else (cy, cx)
        mn, tot, cnt = 1.0, 0.0, 0
        worst = None
        for u in members[small]:
            for v, pv in adj.get(u, {}).items():
                if label[v] == big:
                    if pv < mn:
                        mn, worst = pv, (u, v)
                    tot += pv
                    cnt += 1
        mean = tot / cnt if cnt else 1.0
        if mn < veto or mean < avg:
            conflicts.append({"a": x, "b": y, "p": float(q), "min_cross": float(mn), "mean_cross": float(mean),
                              "worst_pair": worst, "reason": "veto" if mn < veto else "low_mean"})
            continue
        for u in members[small]:
            label[u] = big
        members[big].extend(members.pop(small))
    lab = np.asarray(label)
    return (lab, conflicts) if return_conflicts else lab
