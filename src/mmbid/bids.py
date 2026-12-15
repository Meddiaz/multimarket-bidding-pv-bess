"""Bid curves and market clearing (Boomsma et al. 2014): the accepted volume is linear in the curve volumes.

A curve is a volume x_i at each price point p_i (cumulative, i ordered by increasing price):
- "up":     capacity markets (FCR, mFRR CM) and mFRR EAM up. Accepted: the volume at the highest price point
            <= the clearing price (none if all points are above it). Volumes non-decreasing in i.
- "down":   mFRR EAM down (the operator buys back). Accepted: the volume at the lowest price point >= the
            clearing price. Volumes non-increasing in i; the total offered volume is x_1.
- "interp": DA. Nord Pool interpolates linearly between neighbouring points; prices outside the grid take the
            end volume. Sales positive, volumes non-decreasing in i.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

KIND = {"fcrn2": "up", "fcrn1": "up", "fcrd1": "up", "cm_up": "up", "cm_dn": "up",
        "eam_up": "up", "eam_dn": "down", "da": "interp"}


def weights(kind: str, grid: np.ndarray, price: np.ndarray) -> np.ndarray:
    """W (..., I): accepted volume = (W * x).sum(-1). `grid` (..., I) increasing, `price` (...)."""
    grid = np.asarray(grid, float)
    price = np.asarray(price, float)[..., None]
    n = grid.shape[-1]
    if kind == "up":
        ok = grid <= price + 1e-9
        idx = ok.sum(-1) - 1  # highest qualifying point
        return (np.arange(n) == idx[..., None]) & (idx[..., None] >= 0)
    if kind == "down":
        ok = grid >= price - 1e-9
        idx = n - ok.sum(-1)  # lowest qualifying point
        return (np.arange(n) == idx[..., None]) & (idx[..., None] < n)
    if kind == "interp":
        p = np.clip(price, grid[..., :1], grid[..., -1:])
        hi = np.clip((grid < p).sum(-1, keepdims=True), 1, n - 1)  # p in (grid[hi-1], grid[hi]]
        g0 = np.take_along_axis(grid, hi - 1, -1)
        g1 = np.take_along_axis(grid, hi, -1)
        a = (p - g0) / np.maximum(g1 - g0, 1e-12)  # weight on point hi
        i = np.arange(n)
        return np.where(i == hi, a, 0.0) + np.where(i == hi - 1, 1 - a, 0.0)
    raise ValueError(kind)


@dataclass
class Bid:
    """One submitted curve per delivery period: prices and volumes (T, I), T = hours or quarters."""

    market: str
    prices: np.ndarray
    volumes: np.ndarray

    def clear(self, price: np.ndarray) -> np.ndarray:
        """(T,) accepted volume at the realised clearing price (T,)."""
        return (weights(KIND[self.market], self.prices, price) * self.volumes).sum(-1)

    @property
    def offered(self) -> np.ndarray:
        """(T,) total offered volume (what must be deliverable)."""
        return self.volumes[:, 0] if KIND[self.market] == "down" else self.volumes[:, -1]

    @classmethod
    def price_taking(cls, market: str, volume: np.ndarray, lo: float, hi: float, n: int = 2) -> Bid:
        """Price-independent volume (deterministic benchmark): accepted at any price in [lo, hi]."""
        prices = np.tile(np.linspace(lo, hi, n), (len(volume), 1))
        return cls(market, prices, np.repeat(np.asarray(volume, float)[:, None], n, 1))
