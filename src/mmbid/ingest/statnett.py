"""Statnett 'grunndata' CSV downloads (data/raw/statnett/) -> data/market/{fcr,mfrr_cm}.parquet.

The CSVs are downloaded by hand from Statnett and named <series>_<year>.csv:
  fcr_d2_<year>.csv  (was PrimaryReservesD-2-<year>.csv)
  fcr_d1_<year>.csv  (was PrimaryReservesD-1-<year>.csv)
  mfrr_cm_<year>.csv (was OtherReserves-mFRR-CM-<year>.csv)
Timestamps are local time with an explicit offset; they are stored as UTC period start.
"""
import pandas as pd

from mmbid import paths
from mmbid.schemas import Dataset
from mmbid.store import register_dataset

RAW = paths.RAW / "statnett"
SOURCE = "Statnett grunndata (manual CSV download)"
URL = "https://www.statnett.no/for-aktorer-i-kraftbransjen/tall-og-data-fra-kraftsystemet/"


def _ts(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, format="%d.%m.%Y %H:%M:%S %z", utc=True)


def _read(path) -> pd.DataFrame:
    return pd.read_csv(path, comment="#", encoding="utf-8-sig")


def fcr() -> pd.DataFrame:
    frames = []
    for auction in ("d2", "d1"):
        for f in sorted(RAW.glob(f"fcr_{auction}_*.csv")):
            df = _read(f)
            for product in ("FCR-N", "FCR-D"):
                frames.append(pd.DataFrame({
                    "ts": _ts(df["Time(Local)"]),
                    "auction": "D-2" if auction == "d2" else "D-1",
                    "area": df["Area"],
                    "product": product,
                    "price": df[f"{product} Price EUR/MW"].astype("float64"),
                    "volume": df[f"{product} Volume MW"].astype("float64"),
                }))
    out = pd.concat(frames).drop_duplicates(["ts", "auction", "area", "product"], keep="last")
    return out.sort_values(["ts", "auction", "product", "area"]).reset_index(drop=True)


def mfrr_cm() -> pd.DataFrame:
    df = pd.concat(_read(f) for f in sorted(RAW.glob("mfrr_cm_*.csv")))
    out = pd.DataFrame({
        "ts": _ts(df["Datetime Start"]),
        "area": df["Elspot Area"],
        "direction": df["Direction"],
        "price": df["Price (EUR/MW)"].astype("float64"),
        "volume": df["Volume (MW)"].astype("float64"),
    }).drop_duplicates(["ts", "area", "direction"], keep="last")
    return out.sort_values(["ts", "direction", "area"]).reset_index(drop=True)


def ingest() -> None:
    register_dataset(Dataset(
        id="fcr", title="FCR-N / FCR-D up capacity auctions (D-2 and D-1)",
        description="Marginal capacity price and procured volume per hour, auction, product and bidding zone.",
        file="market/fcr.parquet", source=SOURCE, source_url=URL,
        raw=["raw/statnett/fcr_d2_*.csv", "raw/statnett/fcr_d1_*.csv"],
        ingest="mmbid ingest statnett", resolution="1h",
        key_columns=["auction", "area", "product"], value_columns={"price": "EUR/MW/h", "volume": "MW"},
        notes=[
            "Price is a single Norwegian price (identical in NO1-NO5).",
            "FCR-D is FCR-D up; there is no FCR-D down data. FCR-D volumes are ~0 outside May-Aug 2025.",
            "D-2: an area has no row in hours where it was awarded nothing.",
        ],
    ), fcr())
    register_dataset(Dataset(
        id="mfrr_cm", title="mFRR capacity market (Nordic CM, 07:30 D-1)",
        description="Marginal capacity price and procured volume per hour, bidding zone and direction.",
        file="market/mfrr_cm.parquet", source=SOURCE, source_url=URL,
        raw=["raw/statnett/mfrr_cm_*.csv"], ingest="mmbid ingest statnett", resolution="1h",
        key_columns=["area", "direction"], value_columns={"price": "EUR/MW/h", "volume": "MW"},
        notes=["Both Up and Down are procured. Large spikes in May-Jun 2025 (up to 6 515 EUR/MW/h)."],
    ), mfrr_cm())
