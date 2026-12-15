import math

import pandas as pd

from mmbid import kpis


def test_run_kpis_ratio_of_sums_and_missing_columns():
    days = pd.DataFrame({
        "profit_total": [100.0, 300.0], "perfect_foresight": [200.0, 200.0],
        "imb_quarters": [10, 30], "n_quarters": [96, 96],
        "undelivered_mwh": [0.5, 3.0], "committed_mwh": [50.0, 50.0],
        "bess_cycles": [1.0, 2.0], "export_mwh": [10.0, 20.0],
    })
    k = kpis.run_kpis(days)
    assert k["profit_total"] == 200.0  # mean per day
    assert k["profit_total_sum"] == 400.0  # ratio without denominator = total
    assert math.isclose(k["pf_share"], 100.0)  # 400 / 400, ratio of sums in %
    assert math.isclose(k["imb_quarter_share_r"], 100 * 40 / 192)
    assert math.isclose(k["undelivered_share_r"], 100 * 3.5 / 100)
    assert k["days_undelivered_1mwh"] == 1
    assert k["bess_cycles"] == 1.5 and k["export_mwh"] == 30.0
    assert "fcr_shortfall_mwh" not in k  # column missing: skipped, not zero


def test_key_settings_handles_missing_setup():
    assert kpis.key_settings(None) == {}
    s = kpis.key_settings({"policy": {"id": "S"}, "battery": {"exclusivity": {"scoring": "sos1"}}})
    assert s["Policy"] == "S" and "scoring sos1" in s["Charge/discharge exclusivity"]
