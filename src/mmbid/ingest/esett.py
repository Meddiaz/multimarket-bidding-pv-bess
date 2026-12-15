"""eSett EXP14 single balance prices (data/raw/esett/<zone>_<year>.parquet, fetched by
analysis/price_eda/fetch_esett.py) -> data/market/{imbalance,da_price}.parquet.

The day-ahead price is implied by eSett as imblSalesPrice - imblSpotDifferencePrice. Before 1 Oct 2025
it is hourly (repeated in each quarter-hour), from 1 Oct 2025 it is per 15 min.
"""
import pandas as pd

from mmbid import paths
from mmbid.schemas import Dataset
from mmbid.store import register_dataset

RAW = paths.RAW / "esett"
SOURCE = "eSett Open Data EXP14 (single balance prices)"
URL = "https://api.opendata.esett.com/EXP14/Prices"
RAW_GLOB = ["raw/esett/NO*_*.parquet"]
INGEST = "mmbid ingest esett"


def _raw() -> pd.DataFrame:
    df = pd.concat(pd.read_parquet(p) for p in sorted(RAW.glob("NO*_*.parquet")))
    df = df.assign(ts=pd.to_datetime(df.timestampUTC, utc=True), area=df.mba)
    return df.drop_duplicates(["ts", "area"], keep="last").sort_values(["ts", "area"])


def ingest() -> None:
    df = _raw()
    da = df.imblSalesPrice - df.imblSpotDifferencePrice
    imbalance = pd.DataFrame({
        "ts": df.ts, "area": df.area,
        "imbalance_price": df.imblSalesPrice,
        "up_price": df.upRegPrice,
        "down_price": df.downRegPrice,
        "direction": df.mainDirRegPowerPerMBA.astype("Int8"),
        "spread": df.imblSpotDifferencePrice,
    }).reset_index(drop=True)
    register_dataset(Dataset(
        id="imbalance", title="Imbalance and mFRR regulation prices (eSett)",
        description="Single imbalance price, mFRR up/down regulation prices and dominating direction per ISP.",
        file="market/imbalance.parquet", source=SOURCE, source_url=URL, raw=RAW_GLOB, ingest=INGEST,
        resolution="15min", key_columns=["area"],
        value_columns={"imbalance_price": "EUR/MWh", "up_price": "EUR/MWh", "down_price": "EUR/MWh",
                       "direction": "+1 up / -1 down / 0 none", "spread": "EUR/MWh (imbalance - DA)"},
        notes=["up_price/down_price equal Statnett's published mFRR EAM marginal prices (checked Sep-Oct 2026).",
               "mFRR EAM (15-min) from 4 Mar 2025; earlier prices come from the old hourly RK market."],
    ), imbalance)
    register_dataset(Dataset(
        id="da_price", title="Day-ahead price (implied from eSett)",
        description="Day-ahead price per bidding zone, implied as imbalance price minus eSett's spot difference.",
        file="market/da_price.parquet", source=SOURCE, source_url=URL, raw=RAW_GLOB, ingest=INGEST,
        resolution="15min", key_columns=["area"], value_columns={"price": "EUR/MWh"},
        notes=["Hourly values repeated per quarter-hour before 1 Oct 2025 (15-min DA MTU from then).",
               "Replace with ENTSO-E/Nord Pool DA prices if exact published values are needed."],
    ), pd.DataFrame({"ts": df.ts, "area": df.area, "price": da.round(4)}).reset_index(drop=True))
