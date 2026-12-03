"""Helpers for the local daily reference universe and price files."""

from __future__ import annotations

from datetime import datetime
import shutil
from pathlib import Path
from typing import Sequence

import pandas as pd

from trend_regime_detection.ft_global500_universe import COUNTRY_SUFFIXES


UNIVERSE_FILENAME = "historical_reference_universe.csv"
DAILY_HISTORY_DIR_PREFIX = "daily_stock_history_"
DEFAULT_START_DATE = pd.Timestamp.min
DEFAULT_END_DATE = pd.Timestamp.max


def _resolve_daily_reference_data_sources(
    project_root: Path | None = None,
    snapshot_year: int | None = None,
) -> list[Path]:
    """Return the local daily reference dataset roots under `data/raw`."""

    if project_root is None:
        project_root = Path(__file__).resolve().parents[2]

    raw_root = project_root / "data" / "raw"
    if snapshot_year is None:
        candidates = sorted(
            path for path in raw_root.glob("historical_reference_*") if (path / UNIVERSE_FILENAME).exists()
        )
        return candidates

    candidates = sorted(
        path
        for path in raw_root.glob(f"historical_reference_{snapshot_year}_*")
        if (path / UNIVERSE_FILENAME).exists()
    )
    return candidates


def resolve_daily_reference_snapshot_data_source(
    project_root: Path | None = None,
    snapshot_year: int = 2005,
) -> Path:
    """Return the newest local daily reference dataset for one snapshot year."""

    candidates = _resolve_daily_reference_data_sources(
        project_root=project_root,
        snapshot_year=snapshot_year,
    )
    if not candidates:
        raise FileNotFoundError(
            f"Could not find a historical_reference_{snapshot_year}_* dataset under data/raw"
        )
    return candidates[-1]


def resolve_daily_reference_data_source(project_root: Path | None = None) -> Path:
    """Return the newest local 2005 daily reference dataset under `data/raw`."""

    return resolve_daily_reference_snapshot_data_source(project_root=project_root, snapshot_year=2005)


def _resolve_daily_history_dir(data_source: Path) -> Path:
    """Return the raw daily price directory inside one reference dataset."""

    candidates = sorted(path for path in data_source.glob(f"{DAILY_HISTORY_DIR_PREFIX}*/raw") if path.is_dir())
    if not candidates:
        raise FileNotFoundError(
            f"Could not find a {DAILY_HISTORY_DIR_PREFIX}*/raw folder under {data_source}"
        )
    return candidates[-1]


def _clean_text(value: object) -> str:
    """Return a trimmed string or an empty string for missing values."""

    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _country_suffix(country: object) -> str:
    """Return the short country suffix used in the reference symbol list."""

    return COUNTRY_SUFFIXES.get(_clean_text(country), "")


def _display_symbol_code(symbol: str) -> str:
    """Return a user-facing symbol code with dot separators for share classes."""

    cleaned = _clean_text(symbol)
    if "-" in cleaned and "." not in cleaned:
        return cleaned.replace("-", ".", 1)
    return cleaned


def _requested_symbol(row: pd.Series) -> str:
    """Return the user-facing symbol for one universe row."""

    symbol = _clean_text(row.get("symbol"))
    if symbol:
        if "." in symbol:
            base, suffix = symbol.rsplit(".", 1)
            return f"{_display_symbol_code(base)}.{suffix}"
        return _display_symbol_code(symbol)

    country_suffix = _country_suffix(row.get("country"))
    source_symbol = _clean_text(row.get("source_symbol"))
    company_code = _display_symbol_code(row.get("company_code"))
    base_symbol = company_code or _display_symbol_code(source_symbol.split(".", 1)[0])

    if base_symbol and country_suffix:
        return f"{base_symbol}.{country_suffix}"
    if source_symbol:
        if "." in source_symbol:
            base, suffix = source_symbol.rsplit(".", 1)
            return f"{_display_symbol_code(base)}.{suffix}"
        return _display_symbol_code(source_symbol)
    return company_code


def _file_symbol(row: pd.Series) -> str:
    """Return the raw CSV stem for one universe row."""

    symbol = _clean_text(row.get("symbol"))
    if symbol:
        return symbol

    source_symbol = _clean_text(row.get("source_symbol"))
    if source_symbol:
        return source_symbol

    return _clean_text(row.get("company_code"))


def read_daily_reference_universe(data_source: Path) -> pd.DataFrame:
    """Load the daily reference universe without filtering by raw file presence."""

    universe_csv = data_source / UNIVERSE_FILENAME
    if not universe_csv.exists():
        raise FileNotFoundError(f"Missing universe file: {universe_csv}")

    frame = pd.read_csv(universe_csv)
    if "symbol" not in frame.columns:
        raise ValueError(f"Universe file must contain a 'symbol' column: {universe_csv}")

    universe = frame.copy()
    universe["requested_symbol"] = universe.apply(_requested_symbol, axis=1)
    universe["file_symbol"] = universe.apply(_file_symbol, axis=1)
    sort_columns = [column for column in ["market_cap_rank", "requested_symbol"] if column in universe.columns]
    if sort_columns:
        universe = universe.sort_values(sort_columns, ascending=[True] * len(sort_columns))
    return universe.reset_index(drop=True)


def load_daily_reference_universe(data_source: Path) -> pd.DataFrame:
    """Load the daily reference universe and resolve requested/raw symbol names."""

    universe = read_daily_reference_universe(data_source)

    raw_dir = _resolve_daily_history_dir(data_source)
    universe["raw_exists"] = universe["file_symbol"].apply(
        lambda symbol: bool(symbol) and (raw_dir / f"{symbol}.csv").exists()
    )
    universe = universe.loc[
        universe["raw_exists"]
        & universe["requested_symbol"].astype(str).str.len().gt(0)
    ].copy()

    return universe.reset_index(drop=True)


def list_daily_reference_symbols(data_source: Path) -> list[str]:
    """Return the available user-facing symbols for the daily reference dataset."""

    universe = load_daily_reference_universe(data_source)
    return list(dict.fromkeys(universe["requested_symbol"].astype(str).tolist()))


def materialize_daily_reference_data_source(
    base_data_source: Path,
    requested_symbols: Sequence[str] | None = None,
    donor_data_sources: Sequence[Path] | None = None,
    output_root: Path | None = None,
    output_name: str | None = None,
) -> tuple[Path, list[str], list[str]]:
    """Copy one local daily reference archive and backfill missing raw files locally."""

    if output_root is None:
        output_root = base_data_source.parent
    if output_name is None:
        output_name = f"{base_data_source.name}_offline_{datetime.now():%Y%m%d_%H%M%S}"

    target_data_source = output_root / output_name
    if target_data_source.exists():
        raise FileExistsError(f"Target data source already exists: {target_data_source}")

    shutil.copytree(base_data_source, target_data_source)

    target_raw_dir = _resolve_daily_history_dir(target_data_source)
    if requested_symbols is None:
        universe = read_daily_reference_universe(base_data_source)
        requested_symbols = universe["requested_symbol"].astype(str).tolist()
    else:
        requested_symbols = [symbol for symbol in requested_symbols if str(symbol).strip()]

    if donor_data_sources is None:
        project_root = base_data_source.parents[2]
        donor_data_sources = [
            data_source
            for data_source in _resolve_daily_reference_data_sources(project_root=project_root)
            if data_source != base_data_source
        ]

    copied_symbols: list[str] = []
    missing_symbols: list[str] = []
    for requested_symbol in requested_symbols:
        cleaned_requested_symbol = str(requested_symbol).strip()
        if not cleaned_requested_symbol:
            continue
        try:
            file_symbol = resolve_daily_reference_file_symbol(base_data_source, cleaned_requested_symbol)
        except KeyError:
            missing_symbols.append(cleaned_requested_symbol)
            continue

        target_csv = target_raw_dir / f"{file_symbol}.csv"
        if target_csv.exists():
            continue

        copied = False
        for donor_data_source in donor_data_sources:
            try:
                donor_file_symbol = resolve_daily_reference_file_symbol(
                    donor_data_source,
                    cleaned_requested_symbol,
                )
            except KeyError:
                continue
            donor_raw_dir = _resolve_daily_history_dir(donor_data_source)
            donor_csv = donor_raw_dir / f"{donor_file_symbol}.csv"
            if donor_csv.exists():
                shutil.copy2(donor_csv, target_csv)
                copied_symbols.append(cleaned_requested_symbol)
                copied = True
                break

        if not copied:
            missing_symbols.append(cleaned_requested_symbol)

    return target_data_source, copied_symbols, missing_symbols


def resolve_daily_reference_file_symbol(data_source: Path, requested_symbol: str) -> str:
    """Map a user-facing symbol to the raw CSV stem stored on disk."""

    universe = read_daily_reference_universe(data_source)
    cleaned = _clean_text(requested_symbol).upper()
    if not cleaned:
        raise ValueError("requested_symbol must not be empty")

    matches = universe[
        universe["requested_symbol"].astype(str).str.upper().eq(cleaned)
        | universe["file_symbol"].astype(str).str.upper().eq(cleaned)
    ]
    if matches.empty:
        raise KeyError(f"Symbol not found in daily reference universe: {requested_symbol}")

    return str(matches.iloc[0]["file_symbol"])


def load_daily_reference_history(
    data_source: Path,
    symbol: str,
    start_date: pd.Timestamp = DEFAULT_START_DATE,
    end_date: pd.Timestamp | None = DEFAULT_END_DATE,
) -> pd.DataFrame:
    """Load one daily history CSV and normalize it to the backtest schema."""

    file_symbol = resolve_daily_reference_file_symbol(data_source, symbol)
    raw_dir = _resolve_daily_history_dir(data_source)
    csv_path = raw_dir / f"{file_symbol}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing daily price file: {csv_path}")

    frame = pd.read_csv(csv_path)
    column_lookup = {column.lower(): column for column in frame.columns}
    date_column = column_lookup.get("date", column_lookup.get("datetime"))
    if date_column is None:
        raise ValueError(f"Daily price file is missing a date column: {csv_path}")

    required_columns = ["open", "high", "low", "close", "volume"]
    missing_columns = [column for column in required_columns if column not in column_lookup]
    if missing_columns:
        raise ValueError(
            f"Daily price file is missing columns {missing_columns}: {csv_path}"
        )

    normalized = pd.DataFrame(
        {
            "datetime": pd.to_datetime(frame[date_column], errors="coerce"),
            "open": pd.to_numeric(frame[column_lookup["open"]], errors="coerce"),
            "high": pd.to_numeric(frame[column_lookup["high"]], errors="coerce"),
            "low": pd.to_numeric(frame[column_lookup["low"]], errors="coerce"),
            "close": pd.to_numeric(frame[column_lookup["close"]], errors="coerce"),
            "volume": pd.to_numeric(frame[column_lookup["volume"]], errors="coerce"),
        }
    )
    try:
        normalized["datetime"] = normalized["datetime"].dt.tz_localize(None)
    except TypeError:
        pass

    normalized = normalized.dropna(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)
    effective_start = pd.Timestamp(start_date)
    effective_end = pd.Timestamp(end_date) if end_date is not None else DEFAULT_END_DATE
    filtered = normalized.loc[
        (normalized["datetime"] >= effective_start)
        & (normalized["datetime"] <= effective_end)
    ].copy()
    filtered["symbol"] = symbol
    filtered["timeframe"] = "1d"
    return filtered.reset_index(drop=True)
