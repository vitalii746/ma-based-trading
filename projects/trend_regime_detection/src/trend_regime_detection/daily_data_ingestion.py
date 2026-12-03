"""Download and normalize daily stock history into local raw files."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from io import StringIO
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

import pandas as pd

from trend_regime_detection.ft_global500_universe import YAHOO_EXCHANGE_SUFFIXES


STOOQ_DAILY_URL_TEMPLATE = "https://stooq.com/q/d/l/?s={symbol}&i=d"
DEFAULT_SOURCE_NAME = "yahoo"


@dataclass(frozen=True)
class DownloadResult:
    """Describe one downloaded symbol history."""

    symbol: str
    source_symbol: str
    output_path: Path
    rows: int
    start_date: str | None
    end_date: str | None
    status: str
    error: str | None = None


def normalize_stooq_symbol(symbol: str) -> str:
    """Return a Stooq-compatible symbol string for a repo symbol."""

    cleaned = symbol.strip().lower()
    if cleaned.endswith(".us"):
        base = cleaned[:-3]
        return f"{base.replace('.', '-')}.us"
    return cleaned.replace(".", "-")


def normalize_yahoo_symbol(symbol: str) -> str:
    """Return a Yahoo Finance symbol string for a repo symbol."""

    cleaned = symbol.strip().upper()
    if not cleaned:
        return cleaned

    if "." not in cleaned:
        return cleaned.replace(".", "-")

    base, suffix = cleaned.rsplit(".", 1)
    yahoo_suffix = YAHOO_EXCHANGE_SUFFIXES.get(suffix)
    if yahoo_suffix is None:
        return cleaned.replace(".", "-")

    base = base.replace(".", "-")
    if yahoo_suffix == "":
        return base
    return f"{base}.{yahoo_suffix}"


def _company_name_search_queries(company_name: str) -> list[str]:
    """Return a small set of Yahoo search queries for one historical company name."""

    if not company_name:
        return []

    stopwords = {
        "corporation",
        "corp",
        "incorporated",
        "inc",
        "limited",
        "ltd",
        "plc",
        "sa",
        "ag",
        "nv",
        "co",
        "company",
        "holdings",
        "holding",
        "group",
        "communications",
        "communication",
        "systems",
        "system",
        "motor",
        "motors",
        "stores",
        "telecom",
        "telecommunications",
        "technology",
        "technologies",
        "electronics",
        "industrial",
        "industries",
        "international",
        "services",
        "service",
        "solutions",
        "manufacturing",
        "manufactures",
        "computers",
        "computer",
        "foods",
        "food",
        "energy",
        "petroleum",
        "oil",
        "gas",
        "finance",
        "financial",
        "capital",
    }

    def split_token(token: str) -> list[str]:
        pieces = re.findall(
            r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|\d+",
            token,
        )
        return pieces or [token]

    raw_tokens = re.findall(r"[A-Za-z0-9]+", str(company_name).replace("&", " and "))
    split_words: list[str] = []
    for token in raw_tokens:
        split_words.extend(split_token(token))

    cleaned_words = [word for word in split_words if word.lower() not in stopwords]
    queries: list[str] = []
    if cleaned_words:
        queries.append(" ".join(cleaned_words))
        queries.append("".join(cleaned_words))

    slash_parts = [part.strip() for part in str(company_name).split("/") if part.strip()]
    for part in slash_parts:
        part_tokens = re.findall(r"[A-Za-z0-9]+", part)
        part_words: list[str] = []
        for token in part_tokens:
            part_words.extend(split_token(token))
        part_cleaned = [word for word in part_words if word.lower() not in stopwords]
        if part_cleaned:
            queries.append(" ".join(part_cleaned))
            queries.append("".join(part_cleaned))

    acronym = "".join(word[0] for word in cleaned_words if word)
    if len(acronym) >= 2:
        queries.append(acronym.upper())

    deduped: list[str] = []
    seen: set[str] = set()
    for query in queries:
        normalized = query.strip()
        if normalized and normalized not in seen:
            seen.add(normalized)
            deduped.append(normalized)
    return deduped


def _score_yahoo_quote_symbol(symbol: str, country_suffix: str) -> int:
    """Score one Yahoo symbol candidate for a given country suffix."""

    expected_suffix = YAHOO_EXCHANGE_SUFFIXES.get(country_suffix)
    cleaned = symbol.strip().upper()
    if not cleaned:
        return 0

    if expected_suffix is None:
        return 0
    if expected_suffix == "":
        if "." not in cleaned:
            return 100
        if cleaned.endswith(".US"):
            return 90
        return 0

    if cleaned.endswith(f".{expected_suffix}"):
        return 100
    return 0


def resolve_yahoo_search_candidates(company_name: str, country_suffix: str) -> list[str]:
    """Resolve a company name to likely Yahoo Finance ticker candidates."""

    if not company_name or not country_suffix:
        return []

    yf = _get_yfinance_module()
    candidates: list[tuple[int, int, str]] = []
    queries = _company_name_search_queries(company_name)
    for query_index, query in enumerate(queries):
        try:
            search = yf.Search(query)
        except Exception:  # pragma: no cover - runtime/network dependent
            continue

        for quote in getattr(search, "quotes", []) or []:
            if quote.get("quoteType") != "EQUITY":
                continue
            symbol = quote.get("symbol")
            if not symbol:
                continue
            score = _score_yahoo_quote_symbol(str(symbol), country_suffix)
            if score <= 0:
                continue
            candidates.append((score, query_index, str(symbol).upper()))

    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    resolved: list[str] = []
    seen: set[str] = set()
    for _, _, symbol in candidates:
        if symbol not in seen:
            seen.add(symbol)
            resolved.append(symbol)
    return resolved


def build_stooq_daily_url(symbol: str) -> str:
    """Build the daily CSV URL for one symbol."""

    return STOOQ_DAILY_URL_TEMPLATE.format(symbol=quote(symbol))


def fetch_stooq_daily_history(symbol: str, user_agent: str = "Mozilla/5.0") -> pd.DataFrame:
    """Fetch one symbol from Stooq and return a parsed daily OHLCV frame."""

    source_symbol = normalize_stooq_symbol(symbol)
    request = Request(build_stooq_daily_url(source_symbol), headers={"User-Agent": user_agent})
    try:
        raw_text = urlopen(request, timeout=30).read().decode("utf-8", "ignore")
    except (HTTPError, URLError) as exc:  # pragma: no cover - network failure depends on runtime
        raise RuntimeError(f"Failed to download {symbol} from Stooq: {exc}") from exc

    frame = pd.read_csv(StringIO(raw_text))
    expected_columns = {"Date", "Open", "High", "Low", "Close", "Volume"}
    if not expected_columns.issubset(frame.columns):
        raise ValueError(f"Unexpected Stooq response for {symbol}: {frame.columns.tolist()}")

    frame = frame.rename(
        columns={
            "Date": "date",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = frame.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    return frame[["date", "open", "high", "low", "close", "volume"]]


def _get_yfinance_module():
    """Import yfinance lazily so the workflow can fail with a useful message."""

    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - dependency setup issue
        raise RuntimeError(
            "yfinance is required to download Yahoo Finance history. "
            "Run this workflow via `uv run --with yfinance ...`."
        ) from exc

    return yf


def fetch_yahoo_daily_history(
    symbol: str,
    start_date: date | datetime | pd.Timestamp,
    end_date: date | datetime | pd.Timestamp,
) -> pd.DataFrame:
    """Fetch one symbol from Yahoo Finance and return a parsed daily OHLCV frame."""

    yf = _get_yfinance_module()
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date) + pd.Timedelta(days=1)

    try:
        frame = yf.Ticker(symbol).history(
            start=start_ts,
            end=end_ts,
            auto_adjust=False,
            actions=False,
        )
    except Exception as exc:  # pragma: no cover - network/runtime dependent
        raise RuntimeError(f"Failed to download {symbol} from Yahoo Finance: {exc}") from exc

    if frame.empty:
        raise ValueError(f"No Yahoo Finance data returned for {symbol}")

    frame = frame.reset_index()
    date_column = "Date" if "Date" in frame.columns else frame.columns[0]
    frame = frame.rename(
        columns={
            date_column: "date",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )
    if "date" not in frame.columns:
        raise ValueError(f"Yahoo Finance response for {symbol} is missing a date column")

    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    try:
        frame["date"] = frame["date"].dt.tz_localize(None)
    except TypeError:
        pass

    frame = frame.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    expected_columns = ["date", "open", "high", "low", "close", "volume"]
    missing_columns = [column for column in expected_columns if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"Yahoo Finance response for {symbol} is missing columns: {missing_columns}")
    return frame[expected_columns]


def filter_daily_history(
    frame: pd.DataFrame,
    start_date: date | datetime | pd.Timestamp,
    end_date: date | datetime | pd.Timestamp,
) -> pd.DataFrame:
    """Return the requested date window from one daily history frame."""

    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)
    filtered = frame.loc[(frame["date"] >= start_ts) & (frame["date"] <= end_ts)].copy()
    filtered.reset_index(drop=True, inplace=True)
    return filtered


def load_universe_symbols(
    universe_csv: Path,
    top_n: int | None = None,
) -> pd.DataFrame:
    """Load a universe CSV and return the rows to process."""

    frame = pd.read_csv(universe_csv)
    if "symbol" not in frame.columns:
        raise ValueError(f"Universe file must contain a 'symbol' column: {universe_csv}")

    universe = frame.copy()
    universe["symbol"] = universe["symbol"].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA}).astype("string").str.strip()
    if "source_symbol" in universe.columns:
        universe["source_symbol"] = universe["source_symbol"].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA}).astype("string").str.strip()
        universe["symbol"] = universe["symbol"].fillna(universe["source_symbol"])
    universe = universe[universe["symbol"].notna() & (universe["symbol"] != "")].drop_duplicates(subset=["symbol"], keep="first")

    sort_columns = [column for column in ["rank", "market_cap_rank", "symbol"] if column in universe.columns]
    if sort_columns:
        universe = universe.sort_values(sort_columns, ascending=[True] * len(sort_columns))

    if top_n is not None:
        universe = universe.head(top_n)

    if universe.empty:
        raise ValueError(f"No symbols found in universe file: {universe_csv}")

    return universe.reset_index(drop=True)


def _safe_output_name(symbol: str) -> str:
    """Return a filesystem-friendly file name for one symbol."""

    return symbol.replace("/", "_")


def write_daily_history_csv(frame: pd.DataFrame, output_path: Path) -> None:
    """Write one normalized daily history CSV."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)


def download_daily_universe_history(
    universe_csv: Path,
    output_root: Path,
    start_date: date | datetime | pd.Timestamp,
    end_date: date | datetime | pd.Timestamp,
    top_n: int | None = None,
    source_name: str = DEFAULT_SOURCE_NAME,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Download daily OHLCV history for each symbol in a universe CSV."""

    if source_name not in {"yahoo", "stooq"}:
        raise ValueError(f"Unsupported source: {source_name}")

    universe = load_universe_symbols(universe_csv, top_n=top_n)
    run_dir = output_root / f"daily_stock_history_{datetime.now():%Y%m%d_%H%M%S}"
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    if source_name == "yahoo":
        normalize_symbol = normalize_yahoo_symbol
        fetch_history = fetch_yahoo_daily_history
    else:
        normalize_symbol = normalize_stooq_symbol
        fetch_history = fetch_stooq_daily_history

    manifest_rows: list[dict[str, object]] = []

    for index, row in universe.iterrows():
        symbol = str(row["symbol"])
        print(f"[{index + 1}/{len(universe)}] {symbol}", flush=True)
        source_symbol = (
            str(row["source_symbol"])
            if "source_symbol" in row and pd.notna(row["source_symbol"])
            else normalize_symbol(symbol)
        )
        output_path = raw_dir / f"{_safe_output_name(symbol)}.csv"

        if output_path.exists() and not overwrite:
            frame = pd.read_csv(output_path)
            result = DownloadResult(
                symbol=symbol,
                source_symbol=source_symbol,
                output_path=output_path,
                rows=len(frame),
                start_date=str(frame["date"].min()) if not frame.empty else None,
                end_date=str(frame["date"].max()) if not frame.empty else None,
                status="skipped",
            )
            manifest_rows.append(
                {
                    "symbol": result.symbol,
                    "source_symbol": result.source_symbol,
                    "source_name": source_name,
                    "status": result.status,
                    "rows": result.rows,
                    "start_date": result.start_date,
                    "end_date": result.end_date,
                    "output_path": str(result.output_path),
                    "error": result.error,
                }
            )
            continue

        try:
            if source_name == "yahoo":
                country_suffix = symbol.rsplit(".", 1)[1] if "." in symbol else ""
                candidate_symbols: list[str] = []
                for candidate in [normalize_symbol(symbol), *resolve_yahoo_search_candidates(str(row.get("company_name", "")), country_suffix), source_symbol]:
                    cleaned_candidate = str(candidate).strip().upper()
                    if cleaned_candidate and cleaned_candidate not in candidate_symbols:
                        candidate_symbols.append(cleaned_candidate)

                fetch_errors: list[str] = []
                resolved_source_symbol = source_symbol
                frame = pd.DataFrame()
                for candidate_symbol in candidate_symbols:
                    try:
                        frame = fetch_history(
                            candidate_symbol,
                            start_date=start_date,
                            end_date=end_date,
                        )
                        resolved_source_symbol = candidate_symbol
                        break
                    except Exception as exc:  # pragma: no cover - runtime/network dependent
                        fetch_errors.append(f"{candidate_symbol}: {exc}")
                else:
                    raise RuntimeError("; ".join(fetch_errors[:3]))
            else:
                frame = fetch_history(source_symbol)
                frame = filter_daily_history(frame, start_date=start_date, end_date=end_date)
            write_daily_history_csv(frame, output_path)
            status = "downloaded"
            error = None
        except Exception as exc:  # pragma: no cover - runtime/network dependent
            frame = pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
            status = "failed"
            error = str(exc)

        result = DownloadResult(
            symbol=symbol,
            source_symbol=resolved_source_symbol if source_name == "yahoo" and status == "downloaded" else source_symbol,
            output_path=output_path,
            rows=len(frame),
            start_date=str(frame["date"].min()) if not frame.empty else None,
            end_date=str(frame["date"].max()) if not frame.empty else None,
            status=status,
            error=error,
        )
        manifest_rows.append(
            {
                "symbol": result.symbol,
                "source_symbol": result.source_symbol,
                "source_name": source_name,
                "status": result.status,
                "rows": result.rows,
                "start_date": result.start_date,
                "end_date": result.end_date,
                "output_path": str(result.output_path),
                "error": result.error,
            }
        )

    manifest = pd.DataFrame(manifest_rows)
    manifest_path = run_dir / "download_manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    summary = pd.DataFrame(
        [
            {
                "run_dir": str(run_dir),
                "manifest_path": str(manifest_path),
                "universe_size": len(universe),
                "downloaded": int((manifest["status"] == "downloaded").sum()) if not manifest.empty else 0,
                "skipped": int((manifest["status"] == "skipped").sum()) if not manifest.empty else 0,
                "failed": int((manifest["status"] == "failed").sum()) if not manifest.empty else 0,
                "start_date": str(pd.Timestamp(start_date).date()),
                "end_date": str(pd.Timestamp(end_date).date()),
                "source_name": source_name,
            }
        ]
    )
    summary_path = run_dir / "run_summary.csv"
    summary.to_csv(summary_path, index=False)
    return summary
