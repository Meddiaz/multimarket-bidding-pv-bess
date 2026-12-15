"""LEAR forecaster (mmbid.forecast): recipe on synthetic data, no look-ahead, out-of-sample errors on real data."""
from datetime import date, timedelta

import numpy as np
import pytest

from mmbid.forecast import LearForecaster, lear_day, lear_predict


def test_lear_predict_recovers_sparse_relation():
    rng = np.random.default_rng(0)
    n, p = 84, 120
    Xp = rng.normal(50, 10, (n, p))
    Xp[:, 1] = Xp[:, 0]  # duplicate column (hourly DA repeated in quarter slots) must not break the LARS path
    y = 2 * Xp[:, 0] - Xp[:, 5] + rng.normal(0, 0.5, n)
    xp = rng.normal(50, 10, p)
    xp[1] = xp[0]
    pred = lear_predict(Xp, np.eye(7)[np.arange(n) % 7], y[:, None], xp, np.eye(7)[0])
    assert abs(pred[0] - (2 * xp[0] - xp[5])) < 3.0


def test_lear_predict_constant_target():
    rng = np.random.default_rng(1)
    pred = lear_predict(rng.normal(size=(60, 10)), np.zeros((60, 7)), np.zeros((60, 3)), rng.normal(size=10),
                        np.zeros(7))
    assert np.allclose(pred, 0.0)


def test_lear_day_uses_only_days_up_to_the_gate():
    rng = np.random.default_rng(2)
    days = [date(2025, 1, 1) + timedelta(days=i) for i in range(200)]
    idx = {d: i for i, d in enumerate(days)}
    P = 50 + 10 * rng.standard_normal((200, 4)).cumsum(0) / 10
    t, lag = days[150], 2
    base = lear_day(t, P, idx, lag, (56,))
    P2 = P.copy()
    P2[idx[t] - lag + 1:] += 1000.0  # everything after the latest known day
    assert np.allclose(lear_day(t, P2, idx, lag, (56,)), base)
    P3 = P.copy()
    P3[idx[t] - lag] += 1000.0  # the latest known day itself must matter
    assert not np.allclose(lear_day(t, P3, idx, lag, (56,)), base)


@pytest.fixture(scope="module")
def forecaster(tmp_path_factory):
    from mmbid.market import MarketData

    return LearForecaster(MarketData(), cache_dir=tmp_path_factory.mktemp("fc"))


def test_series_forecast_errors_are_out_of_sample(forecaster):
    d = date(2026, 3, 3)
    days = [d - timedelta(days=k) for k in range(12, 1, -1)]
    sf = forecaster.series_forecast(("cm", "up"), d, days)
    assert sf.point.shape == (24,) and (sf.point >= 0).all()
    assert sf.z_errors.shape == (len(days), 24) and np.isfinite(sf.z_errors).all()
    # the error of training day j is realised minus the forecast made for j itself (stored separately)
    j = days[3]
    real = forecaster.matrix(("cm", "up"))[forecaster.idx[j]]
    fc_j = np.maximum(forecaster.point(("cm", "up"), j), 0)
    assert np.allclose(sf.z_errors[3], np.arcsinh(real / 10) - np.arcsinh(fc_j / 10))
    assert (forecaster.dir / "cm_up" / f"{d.isoformat()}.npy").exists()
