"""Point forecasts made at the first planning gate (D-2 ~17:00) and their error libraries.

Default (`Case.forecast.method = "lear"`, since 3 Dec 2026; design_rationale entry 20):

- Every price series (DA per quarter slot, FCR per auction and mFRR CM per direction per hour) is forecast with
  LEAR as in Lago et al. (2021), recalibrated every day: inputs are all slots of four lag days (the latest known
  delivery day, the two before it, and D-7) plus weekday dummies; prices are scaled by median/MAD and asinh; the
  LASSO penalty is chosen by AIC on the LARS path and the model refitted by coordinate descent; the forecast is
  the average over 56- and 84-day calibration windows. Reserve models add the DA forecast of D, D-1 and D-7 as
  the exogenous input (LEAR uses load and wind forecasts, which we do not have).
- Errors are the model's own out-of-sample errors on the training days (each day forecast with information of
  its own gate 1), as Klæboe et al. (2022) build scenarios from the past errors of a real forecast.
- Forecasts are stored per series and day in `.cache/forecasts/` (computed once, shared by every run). Delete
  that folder after re-ingesting corrected history.

Legacy (`method = "legacy"`, runs before 3 Dec 2026): a reduced LEAR for DA (37 inputs, BIC) and a pooled ridge
ARX per reserve series, with in-sample residuals as errors.

PV: the ECMWF forecast is the point forecast (data); its errors are the past days' errors, drawn jointly with
the price errors (scenarios.py).
Scenario = forecast + error path of one past day, in asinh space.
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LassoLarsIC, Ridge, lars_path

from mmbid.market import MarketData

DA_SCALE, RES_SCALE = 50.0, 10.0
# latest known delivery day at gate 1 (D-2 ~17:00), as a lag in days relative to D
RESERVE_LAGS = {("fcr", "N", 1): 1, ("fcr", "N", 2): 2, ("fcr", "DU", 1): 1, ("fcr", "DU", 2): 2,
                ("cm", "up"): 1, ("cm", "down"): 1}


def _z(p, s):
    return np.arcsinh(np.asarray(p) / s)


def _p(z, s):
    return np.sinh(z) * s


@dataclass
class SeriesForecast:
    point: np.ndarray  # forecast for day D, per slot (price units)
    z_point: np.ndarray  # same in transformed space
    z_errors: np.ndarray  # (n_train_days, slots) in-sample residuals
    train_days: list[date]
    scale: float
    info: dict = field(default_factory=dict)  # model internals for inspection (feature names, coefficients)

    def scenario(self, j: int) -> np.ndarray:
        """Price path of day D under the error of training day j."""
        z = self.z_point + self.z_errors[j]
        if "z_range" in self.info:  # stay within the training range, so sinh cannot blow small errors up
            z = np.clip(z, *self.info["z_range"])
        return _p(z, self.scale)


def train_days(d: date, n: int, data_start: date, lag: int = 2) -> list[date]:
    last = d - timedelta(days=lag)
    first = max(data_start + timedelta(days=7), last - timedelta(days=n - 1))
    return [first + timedelta(days=i) for i in range((last - first).days + 1)]


DA_FEATURES = (["same slot D-1", "same slot D-2", "same slot D-7"] + [f"D-1 hour {h:02d}" for h in range(24)]
               + ["D-1 mean", "D-1 min", "D-1 max"] + ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
RESERVE_FEATURES = ["latest known (same hour)", "7-day mean (same hour)", "latest known day mean",
                    "DA forecast (hour)"] + [f"hour {h:02d}" for h in range(24)]


def forecast_da(md: MarketData, d: date, days: list[date]) -> SeriesForecast:
    hist = [days[0] - timedelta(days=7) + timedelta(days=i) for i in range((d - days[0]).days + 7)]
    z = _z(MarketData.slots(md.da, hist, 96), DA_SCALE)
    idx = {x: i for i, x in enumerate(hist)}

    def feats(t: date, q: int):
        y1 = z[idx[t - timedelta(days=1)]]
        hourly = y1.reshape(24, 4).mean(1)
        dow = np.eye(7)[t.weekday()]
        return np.r_[y1[q], z[idx[t - timedelta(days=2)], q], z[idx[t - timedelta(days=7)], q],
                     hourly, y1.mean(), y1.min(), y1.max(), dow]

    point, errors = np.zeros(96), np.zeros((len(days), 96))
    coef, intercept, alpha = np.zeros((96, 37)), np.zeros(96), np.zeros(96)
    for q in range(96):
        X = np.array([feats(t, q) for t in days])
        y = np.array([z[idx[t], q] for t in days])
        mu, sd = X.mean(0), X.std(0) + 1e-9
        model = LassoLarsIC(criterion="bic").fit((X - mu) / sd, y)
        errors[:, q] = y - model.predict((X - mu) / sd)
        # never extrapolate beyond the training range (guards against regime starts and outlier features)
        point[q] = np.clip(model.predict(((feats(d, q) - mu) / sd)[None])[0], y.min(), y.max())
        coef[q], intercept[q], alpha[q] = model.coef_, model.intercept_, model.alpha_
    info = {"model": "LEAR", "z_range": (z.min(), z.max()), "features": DA_FEATURES, "coef": coef,
            "intercept": intercept, "alpha": alpha,
            "standardised": True}
    return SeriesForecast(_p(point, DA_SCALE), point, errors, days, DA_SCALE, info)


def _reserve_series(md: MarketData, key) -> pd.Series:
    if key[0] == "fcr":
        return md.fcr[(key[1], key[2])]
    return md.cm[key[1]]


def forecast_reserve(md: MarketData, key, d: date, days: list[date],
                     da_hourly: dict[date, np.ndarray]) -> SeriesForecast:
    lag = RESERVE_LAGS[key]
    hist = [days[0] - timedelta(days=lag + 7) + timedelta(days=i) for i in range((d - days[0]).days + lag + 7)]
    z = _z(MarketData.slots(_reserve_series(md, key), hist, 24), RES_SCALE)
    idx = {x: i for i, x in enumerate(hist)}

    def feats(t: date):
        known = z[idx[t - timedelta(days=lag)]]
        week = np.mean([z[idx[t - timedelta(days=lag + k)]] for k in range(7)], axis=0)
        da = _z(da_hourly[t], DA_SCALE)
        return np.column_stack([known, week, np.full(24, known.mean()), da, np.eye(24)])

    X = np.vstack([feats(t) for t in days])
    y = np.concatenate([z[idx[t]] for t in days])
    model = Ridge(alpha=1.0).fit(X, y)
    errors = (y - model.predict(X)).reshape(len(days), 24)
    point = model.predict(feats(d)).clip(y.min(), y.max())  # e.g. FCR-D up D-1 starts trading in May 2026
    info = {"model": "ARX", "z_range": (y.min(), y.max()), "features": RESERVE_FEATURES, "coef": model.coef_,
            "intercept": model.intercept_,
            "lag": lag, "standardised": False}
    return SeriesForecast(np.maximum(_p(point, RES_SCALE), 0.0), point, errors, days, RES_SCALE, info)


# ------------------------------------------------------------------------------------------------ LEAR (default)
LEAR_VERSION = 1  # bump when the recipe changes, so old cached forecasts are not reused
RESERVE_KEYS = (("fcr", "N", 1), ("fcr", "DU", 1), ("fcr", "N", 2), ("fcr", "DU", 2), ("cm", "up"), ("cm", "down"))


class _Invariant:
    """Median/MAD standardisation followed by asinh, per column (Lago et al. 2021, eq. 2)."""

    def fit(self, a: np.ndarray) -> _Invariant:
        self.med = np.median(a, 0)
        mad = np.median(np.abs(a - self.med), 0) * 1.4826  # consistent with the std of a normal distribution
        sd = a.std(0)
        self.mad = np.where(mad > 1e-6, mad, np.where(sd > 1e-6, sd, 1.0))  # flat stretches (e.g. FCR-D up = 0)
        return self

    def tf(self, a: np.ndarray) -> np.ndarray:
        return np.arcsinh((a - self.med) / self.mad)

    def inv(self, z: np.ndarray) -> np.ndarray:
        return np.sinh(z) * self.mad + self.med


def _aic_alpha(X: np.ndarray, y: np.ndarray) -> float:
    """LASSO penalty minimising RSS/var(y) + 2 df along the LARS path: the AIC of LassoLarsIC before scikit-learn
    1.1, which Lago et al.'s epftoolbox relies on (newer versions need n_samples > n_features)."""
    Xc, yc = X - X.mean(0), y - y.mean()
    try:
        alphas, _, coefs = lars_path(Xc, yc, method="lasso", max_iter=2500)
    except ValueError:  # near-collinear inputs left after de-duplication: a tiny jitter, no effect on the fit
        Xc = Xc + np.random.default_rng(0).normal(0, 1e-6, Xc.shape)
        alphas, _, coefs = lars_path(Xc, yc, method="lasso", max_iter=2500)
    rss = ((yc[:, None] - Xc @ coefs) ** 2).sum(0)
    df = (np.abs(coefs) > 1e-12).sum(0)
    return float(alphas[np.argmin(rss / y.var() + 2 * df)])


def lear_predict(Xp: np.ndarray, Xd: np.ndarray, Y: np.ndarray, xp: np.ndarray, xd: np.ndarray) -> np.ndarray:
    """One LASSO per target column. Xp: price-like inputs (n, p), scaled with `_Invariant`; Xd: dummies (n, k),
    unscaled; Y: targets (n, slots); xp, xd: inputs of the day to forecast. Returns the forecast per slot."""
    sx, sy = _Invariant().fit(Xp), _Invariant().fit(Y)
    X, x = np.c_[sx.tf(Xp), Xd], np.r_[sx.tf(xp[None])[0], xd]
    # identical columns (DA before Oct 2025 is hourly, so 4 quarter slots repeat) and constants carry no
    # information and make the LARS path degenerate: keep one copy
    _, keep = np.unique(X.round(10), axis=1, return_index=True)
    keep = np.sort(keep[X[:, keep].std(0) > 1e-9])
    X, x = X[:, keep], x[keep]
    Z, out = sy.tf(Y), np.zeros(Y.shape[1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # LARS warns on the degenerate steps it drops
        for s in range(Y.shape[1]):
            y = Z[:, s]
            if y.std() < 1e-9:
                out[s] = y.mean()
                continue
            alpha = max(_aic_alpha(X, y), 1e-6)
            out[s] = Lasso(alpha=alpha, max_iter=2500).fit(X, y).predict(x[None])[0]
    return sy.inv(out[None])[0]


def lear_day(t: date, P: np.ndarray, idx: dict[date, int], lag: int, windows: tuple[int, ...],
             exo: np.ndarray | None = None) -> np.ndarray:
    """LEAR forecast of series P (days, slots) for day t, made when day t - lag is the latest known delivery day.

    Lag days are t-lag, t-lag-1, t-lag-2 and t-7 (Lago et al.'s d-1, d-2, d-3, d-7 shifted to what is known);
    `exo` (days, 24) adds an exogenous forecast at t, t-1 and t-7. Training targets are days <= t - lag, so
    nothing after the gate is used. Returns the average over the calibration windows."""
    lagdays = sorted({lag, lag + 1, lag + 2, 7})

    def feats(u: date) -> tuple[np.ndarray, np.ndarray]:
        xp = np.concatenate([P[idx[u - timedelta(days=k)]] for k in lagdays])
        if exo is not None:
            xp = np.r_[xp, exo[idx[u]], exo[idx[u - timedelta(days=1)]], exo[idx[u - timedelta(days=7)]]]
        return xp, np.eye(7)[u.weekday()]

    xp, xd = feats(t)
    preds = []
    for w in windows:
        tr = [t - timedelta(days=lag + i) for i in range(w)][::-1]
        F = [feats(u) for u in tr]
        preds.append(lear_predict(np.array([f[0] for f in F]), np.array([f[1] for f in F]),
                                  np.array([P[idx[u]] for u in tr]), xp, xd))
    return np.mean(preds, 0)


def _series_name(key) -> str:
    return "da" if key == "da" else "_".join(str(k) for k in key)


class LearForecaster:
    """Daily-recalibrated LEAR point forecasts per series and day (made at that day's gate 1), cached on disk.

    `ensure` computes missing forecasts in parallel (joblib); `series_forecast` assembles the point forecast of day
    D with the out-of-sample errors of its training days. DA forecasts are computed first because the reserve
    models use them as exogenous inputs."""

    def __init__(self, md: MarketData, windows: tuple[int, ...] = (56, 84), cache_dir: str | Path = ".cache/forecasts",
                 n_jobs: int = -1):
        self.md, self.windows, self.n_jobs = md, tuple(windows), n_jobs
        tag = f"{md.area}_lear-v{LEAR_VERSION}_w{'-'.join(map(str, self.windows))}"
        self.dir = Path(cache_dir) / tag
        first = md.da.index.min().tz_convert("Europe/Oslo").date() + timedelta(days=1)
        last = md.da.index.max().tz_convert("Europe/Oslo").date() - timedelta(days=1)
        self.days = [first + timedelta(days=i) for i in range((last - first).days + 1)]
        self.idx = {d: i for i, d in enumerate(self.days)}
        self._mat: dict = {}
        self._mem: dict = {}

    # data ----------------------------------------------------------------------------------------------------
    def matrix(self, key) -> np.ndarray:
        """Realised prices (days, slots): 96 quarter slots for DA, 24 hours for reserves (NaN before the data)."""
        if key not in self._mat:
            s = self.md.da if key == "da" else _reserve_series(self.md, key)
            self._mat[key] = MarketData.slots(s, self.days, 96 if key == "da" else 24)
        return self._mat[key]

    @staticmethod
    def lag(key) -> int:
        return 1 if key == "da" else RESERVE_LAGS[key]

    def _needed_span(self, key, t: date) -> date:
        """Earliest day whose data the forecast of t reads."""
        return t - timedelta(days=self.lag(key) + 2 + max(self.windows) + 7)

    # cache ---------------------------------------------------------------------------------------------------
    def _path(self, key, t: date) -> Path:
        return self.dir / _series_name(key) / f"{t.isoformat()}.npy"

    def _load(self, key, t: date) -> np.ndarray | None:
        if (key, t) in self._mem:
            return self._mem[(key, t)]
        p = self._path(key, t)
        if not p.exists():
            return None
        self._mem[(key, t)] = v = np.load(p)
        return v

    def _store(self, key, t: date, v: np.ndarray) -> None:
        p = self._path(key, t)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{os.getpid()}.tmp.npy")
        np.save(tmp, v)
        os.replace(tmp, p)  # atomic: parallel runs may write the same day
        self._mem[(key, t)] = v

    # computing -----------------------------------------------------------------------------------------------
    def _exo(self, days: list[date]) -> np.ndarray:
        """Hourly DA forecasts as the reserve models' exogenous input (zeros where not needed)."""
        exo = np.zeros((len(self.days), 24))
        for u in days:
            exo[self.idx[u]] = self._load("da", u).reshape(24, 4).mean(1)
        return exo

    def ensure(self, keys, days) -> None:
        """Compute and store every missing forecast of `keys` for `days` (parallel over days)."""
        from joblib import Parallel, delayed

        keys, days = list(keys), sorted(set(days))
        for t in days:
            if t not in self.idx or self._needed_span("da" if "da" in keys else keys[0], t) < self.days[0]:
                raise ValueError(f"not enough price history to forecast {t}")
        da_days = set(days) if "da" in keys else set()
        for key in keys:  # reserve forecasts read DA forecasts at u, u-1, u-7 for every training day u
            if key != "da":
                for t in days:
                    for i in range(self.lag(key) + max(self.windows) + 8):
                        da_days.add(t - timedelta(days=i))
        jobs = [("da", sorted(t for t in da_days if self._load("da", t) is None))]
        jobs += [(k, [t for t in days if self._load(k, t) is None]) for k in keys if k != "da"]
        for key, todo in jobs:
            if not todo:
                continue
            P = self.matrix(key)
            exo = None if key == "da" else self._exo(sorted({t - timedelta(days=i) for t in todo
                                                             for i in range(self.lag(key) + max(self.windows) + 8)}))
            out = Parallel(n_jobs=self.n_jobs, batch_size=2)(
                delayed(lear_day)(t, P, self.idx, self.lag(key), self.windows, exo) for t in todo)
            for t, v in zip(todo, out, strict=True):
                if not np.isfinite(v).all():
                    raise ValueError(f"LEAR forecast of {key} for {t} is not finite (missing price data?)")
                self._store(key, t, v)

    def point(self, key, t: date) -> np.ndarray:
        v = self._load(key, t)
        if v is None:
            self.ensure([key], [t])
            v = self._load(key, t)
        return v

    def series_forecast(self, key, d: date, days: list[date]) -> SeriesForecast:
        """Point forecast of day d + out-of-sample errors (asinh space) of the training days `days`."""
        self.ensure([key], [d, *days])
        scale = DA_SCALE if key == "da" else RES_SCALE
        P = self.matrix(key)
        real = np.array([P[self.idx[j]] for j in days])
        fc = np.array([self.point(key, j) if key == "da" else np.maximum(self.point(key, j), 0.0) for j in days])
        errors = _z(real, scale) - _z(fc, scale)
        zr = _z(real, scale)
        z_range = (float(zr.min()), float(zr.max()))
        # the point forecast stays within the realised range of the training days (decisions.md, forecast clamp:
        # guards against extrapolation at regime starts such as FCR-D up D-1 in May 2026); stored values are raw
        z_point = np.clip(_z(self.point(key, d), scale), *z_range)
        if key != "da":
            z_point = np.maximum(z_point, 0.0)
        info = {"model": "LEAR", "errors": "out-of-sample", "lag": self.lag(key), "windows": list(self.windows),
                "z_range": z_range, "forecasts": fc}
        return SeriesForecast(_p(z_point, scale), z_point, errors, list(days), scale, info)
