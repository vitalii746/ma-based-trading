"""Data loading helpers for the trend regime detection project."""

from pathlib import Path
import zipfile

import pandas as pd


DEFAULT_START_DATE = pd.Timestamp.min
DEFAULT_END_DATE = pd.Timestamp("2025-12-31 23:59:59")
DIRECT_TIMEFRAMES = {"1h": "H1", "4h": "H4", "1d": "D1", "1W": "W1"}


def resolve_data_source(project_root: Path | None = None) -> Path:
    """Return the extracted dataset directory or zip archive path."""

    if project_root is None:
        project_root = Path(__file__).resolve().parents[2]

    extracted_dir = project_root / "data" / "raw" / "usa_stocks_prices_ohlcv"
    zip_path = project_root / "data" / "raw" / "usa_stocks_prices_ohlcv.zip"
    shared_zip_path = project_root.parents[1] / "data" / "raw" / "archive.zip"

    if extracted_dir.exists():
        return extracted_dir
    if zip_path.exists():
        return zip_path
    if shared_zip_path.exists():
        return shared_zip_path

    raise FileNotFoundError("Could not find the extracted dataset directory or zip archive")


def list_symbols(data_source: Path, timeframe_code: str = "H1") -> list[str]:
    """List all available symbols for a given timeframe code."""

    symbols: set[str] = set()

    if data_source.is_dir():
        timeframe_dir = data_source / timeframe_code
        for csv_path in timeframe_dir.glob("*.csv"):
            symbols.add(csv_path.stem.rsplit("_", 1)[0])
    else:
        with zipfile.ZipFile(data_source) as archive:
            prefix = f"{timeframe_code}/"
            for name in archive.namelist():
                if not name.startswith(prefix) or not name.endswith(".csv"):
                    continue
                symbols.add(Path(name).stem.rsplit("_", 1)[0])

    return sorted(symbols)


def load_timeframe_data(
    data_source: Path,
    symbol: str,
    timeframe_code: str,
    start_date: pd.Timestamp = DEFAULT_START_DATE,
    end_date: pd.Timestamp = DEFAULT_END_DATE,
) -> pd.DataFrame:
    """Load one symbol and timeframe, filtered to the available date window."""

    file_name = f"{symbol}_{timeframe_code}.csv"

    if data_source.is_dir():
        csv_path = data_source / timeframe_code / file_name
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing data file: {csv_path}")
        frame = pd.read_csv(
            csv_path,
            usecols=["datetime", "open", "high", "low", "close", "volume"],
            dtype={
                "open": "float64",
                "high": "float64",
                "low": "float64",
                "close": "float64",
                "volume": "float64",
            },
        )
    else:
        archive_member = f"{timeframe_code}/{file_name}"
        with zipfile.ZipFile(data_source) as archive:
            with archive.open(archive_member) as handle:
                frame = pd.read_csv(
                    handle,
                    usecols=["datetime", "open", "high", "low", "close", "volume"],
                    dtype={
                        "open": "float64",
                        "high": "float64",
                        "low": "float64",
                        "close": "float64",
                        "volume": "float64",
                    },
                )

    frame["datetime"] = pd.to_datetime(frame["datetime"], utc=False)
    frame = frame.sort_values("datetime").reset_index(drop=True)

    available_start = frame["datetime"].min()
    effective_start = available_start if start_date == pd.Timestamp.min else max(available_start, start_date)
    effective_end = min(frame["datetime"].max(), end_date)

    mask = (frame["datetime"] >= effective_start) & (frame["datetime"] <= effective_end)
    filtered = frame.loc[mask, ["datetime", "open", "high", "low", "close", "volume"]].copy()
    filtered["symbol"] = symbol
    filtered["timeframe"] = timeframe_code
    return filtered.reset_index(drop=True)


def load_symbol_history(
    data_source: Path,
    symbol: str,
    timeframe: str,
    start_date: pd.Timestamp = DEFAULT_START_DATE,
    end_date: pd.Timestamp = DEFAULT_END_DATE,
) -> pd.DataFrame:
    """Load one symbol in one requested user timeframe."""

    if timeframe in DIRECT_TIMEFRAMES:
        return load_timeframe_data(
            data_source=data_source,
            symbol=symbol,
            timeframe_code=DIRECT_TIMEFRAMES[timeframe],
            start_date=start_date,
            end_date=end_date,
        )

    if timeframe in {"2h", "3h"}:
        from trend_regime_detection.resample import resample_intraday

        hourly = load_timeframe_data(
            data_source=data_source,
            symbol=symbol,
            timeframe_code="H1",
            start_date=start_date,
            end_date=end_date,
        )
        return resample_intraday(hourly, hours=int(timeframe[0]))

    raise ValueError(f"Unsupported timeframe: {timeframe}")
