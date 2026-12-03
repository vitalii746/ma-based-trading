"""Build a 2005 FT Global 500 reference universe from the archived PDF."""

from __future__ import annotations

from collections.abc import Iterable
from io import BytesIO
from pathlib import Path
import re
from urllib.request import Request, urlopen

import pandas as pd

from trend_regime_detection.market_cap_universe import fetch_market_cap_ranking


FT_GLOBAL500_PDF_URL = (
    "https://web.archive.org/web/20050906205616id_/"
    "http://specials.ft.com/spdocs/global500_2005.pdf"
)
FT_GLOBAL500_2015_XLS_URL = (
    "https://web.archive.org/web/20160801064230if_/"
    "http://im.ft-static.com/content/images/b38c350e-169d-11e5-b07f-00144feabdc0.xls"
)
FT_GLOBAL500_SNAPSHOT_DATE = pd.Timestamp("2005-03-31 00:00:00")
FT_GLOBAL500_2015_SNAPSHOT_DATE = pd.Timestamp("2015-03-31 00:00:00")
DEFAULT_USER_AGENT = "Mozilla/5.0"

COUNTRY_SUFFIXES = {
    "US": "US",
    "UK": "UK",
    "UAE": "AE",
    "US/UK": "US",
    "Netherlands/UK": "NL",
    "Australia/UK": "AU",
    "Ireland/UK": "IE",
    "France/UK": "FR",
    "United States": "US",
    "United Kingdom": "UK",
    "United Arab Emirates": "AE",
    "Netherlands": "NL",
    "Switzerland": "CH",
    "Germany": "DE",
    "France": "FR",
    "Japan": "JP",
    "Spain": "ES",
    "Italy": "IT",
    "Canada": "CA",
    "Australia": "AU",
    "Brazil": "BR",
    "India": "IN",
    "Mexico": "MX",
    "Russia": "RU",
    "Singapore": "SG",
    "Thailand": "TH",
    "Portugal": "PT",
    "Finland": "FI",
    "Sweden": "SE",
    "Norway": "NO",
    "Ireland": "IE",
    "Denmark": "DK",
    "Belgium": "BE",
    "Turkey": "TR",
    "Austria": "AT",
    "Luxembourg": "LU",
    "Malaysia": "MY",
    "Taiwan": "TW",
    "China": "CN",
    "Saudi Arabia": "SA",
    "South Africa": "ZA",
    "New Zealand": "NZ",
    "Israel": "IL",
    "Greece": "GR",
    "Pakistan": "PK",
    "Indonesia": "ID",
    "Philippines": "PH",
    "Chile": "CL",
    "Poland": "PL",
    "Hungary": "HU",
    "Argentina": "AR",
    "Qatar": "QA",
    "Kuwait": "KW",
    "Bermuda": "BM",
    "Puerto Rico": "PR",
    "Jersey": "JE",
    "Guernsey": "GG",
    "Isle of Man": "IM",
    "Hong Kong": "HK",
    "South Korea": "KR",
    "Czech Republic": "CZ",
}

YAHOO_EXCHANGE_SUFFIXES = {
    "US": "",
    "UK": "L",
    "AE": "AD",
    "SA": "SR",
    "NL": "AS",
    "AU": "AX",
    "IE": "IR",
    "FR": "PA",
    "CH": "SW",
    "DE": "DE",
    "JP": "T",
    "ES": "MC",
    "IT": "MI",
    "CA": "TO",
    "BR": "SA",
    "IN": "NS",
    "MX": "MX",
    "RU": "ME",
    "SG": "SI",
    "TH": "BK",
    "PT": "LS",
    "FI": "HE",
    "SE": "ST",
    "NO": "OL",
    "DK": "CO",
    "BE": "BR",
    "TR": "IS",
    "AT": "VI",
    "LU": "LU",
    "MY": "KL",
    "TW": "TW",
    "CN": "SS",
    "ZA": "JO",
    "NZ": "NZ",
    "IL": "TA",
    "GR": "AT",
    "PK": "KA",
    "ID": "JK",
    "PH": "PS",
    "CL": "SN",
    "PL": "WA",
    "HU": "BD",
    "AR": "BA",
    "QA": "QA",
    "KW": "KW",
    "BM": "",
    "PR": "",
    "JE": "L",
    "GG": "L",
    "IM": "L",
    "HK": "HK",
    "KR": "KS",
    "CZ": "PR",
}

_PDF_ROW_COUNTRIES: tuple[str, ...] = tuple(
    sorted(
        {
            "Netherlands/UK",
            "Australia/UK",
            "United Arab Emirates",
            "South Korea",
            "Saudi Arabia",
            "Hong Kong",
            "Czech Republic",
            "United States",
            "United Kingdom",
            "Netherlands",
            "Switzerland",
            "Germany",
            "France",
            "Japan",
            "Spain",
            "Italy",
            "Canada",
            "Australia",
            "Brazil",
            "India",
            "Mexico",
            "Russia",
            "Singapore",
            "Thailand",
            "Portugal",
            "Finland",
            "Sweden",
            "Norway",
            "Ireland",
            "Denmark",
            "Belgium",
            "Turkey",
            "Austria",
            "Luxembourg",
            "Malaysia",
            "Taiwan",
            "China",
            "South Africa",
            "New Zealand",
            "Israel",
            "Greece",
            "Pakistan",
            "Indonesia",
            "Philippines",
            "Chile",
            "Poland",
            "Hungary",
            "Argentina",
            "Qatar",
            "Kuwait",
            "Bermuda",
            "Puerto Rico",
            "Jersey",
            "Guernsey",
            "Isle of Man",
            "Ireland/UK",
            "France/UK",
            "US/UK",
            "UAE",
            "US",
            "UK",
        },
        key=len,
        reverse=True,
    )
)

_ROW_RE = re.compile(
    r"^(?P<market_cap_rank>\d+)"
    r"(?:\s+(?P<previous_rank>\d+))?"
    r"\s+(?P<company_name>.*?)"
    r"\s+(?P<country>" + "|".join(re.escape(country) for country in _PDF_ROW_COUNTRIES) + r")"
    r"\s+(?P<market_cap_usd_millions>[\d,]+\.\d+)"
    r"\s+(?P<rest>.*)$"
)
_LINE_PREFIX_RE = re.compile(r"^\d+(?:\s+\d+)?\s+")


def normalize_company_name(name: str) -> str:
    """Normalize a company name for merge/join purposes."""

    words = re.findall(r"[a-z0-9]+", str(name).lower().replace("&", " and "))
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
    filtered = [word for word in words if word not in stopwords]
    return "".join(filtered)


def _extract_pdf_text(pdf_url: str, user_agent: str = DEFAULT_USER_AGENT) -> str:
    """Download the archived PDF and extract its text with pypdf."""

    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - dependency setup issue
        raise RuntimeError(
            "pypdf is required to parse the archived FT Global 500 PDF. "
            "Run this workflow via `uv run --with pypdf ...`."
        ) from exc

    request = Request(pdf_url, headers={"User-Agent": user_agent})
    data = urlopen(request, timeout=60).read()
    reader = PdfReader(BytesIO(data))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def _load_xlrd_module():
    """Import xlrd lazily so the 2015 workbook parser stays optional."""

    try:
        import xlrd
    except ImportError as exc:  # pragma: no cover - dependency setup issue
        raise RuntimeError(
            "xlrd is required to parse the archived FT Global 500 workbook. "
            "Run this workflow via `uv run --with xlrd ...`."
        ) from exc

    return xlrd


def _extract_workbook_rows(workbook_url: str, user_agent: str = DEFAULT_USER_AGENT) -> list[list[object]]:
    """Download one archived workbook and return the first sheet rows."""

    request = Request(workbook_url, headers={"User-Agent": user_agent})
    data = urlopen(request, timeout=60).read()
    xlrd = _load_xlrd_module()
    workbook = xlrd.open_workbook(file_contents=data)
    sheet = workbook.sheet_by_index(0)
    return [sheet.row_values(index) for index in range(sheet.nrows)]


def parse_ft_global500_workbook(workbook_rows: list[list[object]]) -> pd.DataFrame:
    """Parse the archived FT Global 500 workbook rows into a table."""

    rows: list[dict[str, object]] = []
    for row in workbook_rows:
        if len(row) < 5:
            continue
        try:
            market_cap_rank = int(row[0])
        except Exception:
            continue

        company_name = str(row[2]).strip()
        country = str(row[3]).strip()
        try:
            market_cap_usd_millions = float(row[4])
        except Exception:
            continue
        previous_rank: object = pd.NA
        if len(row) > 1 and str(row[1]).strip():
            try:
                previous_rank = int(row[1])
            except Exception:
                previous_rank = pd.NA

        rows.append(
            {
                "market_cap_rank": market_cap_rank,
                "previous_rank": previous_rank,
                "company_name": company_name,
                "country": country,
                "market_cap_usd_millions": market_cap_usd_millions,
                "source_line": " ".join(str(value).strip() for value in row if str(value).strip()),
            }
        )

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("Could not parse any rows from the archived FT Global 500 workbook")

    frame = frame.sort_values("market_cap_rank", ascending=True, ignore_index=True)
    frame["snapshot_date"] = FT_GLOBAL500_2015_SNAPSHOT_DATE
    return frame[
        [
            "market_cap_rank",
            "previous_rank",
            "company_name",
            "country",
            "market_cap_usd_millions",
            "snapshot_date",
            "source_line",
        ]
    ]


def parse_ft_global500_text(
    pdf_text: str,
    expected_rows: int | None = 500,
) -> pd.DataFrame:
    """Parse the extracted FT Global 500 PDF text into a table."""

    rows: list[dict[str, object]] = []
    for raw_line in pdf_text.splitlines():
        line = " ".join(raw_line.split())
        if not line or not _LINE_PREFIX_RE.match(line):
            continue
        match = _ROW_RE.match(line)
        if not match:
            continue

        rows.append(
            {
                "market_cap_rank": int(match.group("market_cap_rank")),
                "previous_rank": (
                    int(match.group("previous_rank"))
                    if match.group("previous_rank") is not None
                    else pd.NA
                ),
                "company_name": match.group("company_name").strip(),
                "country": match.group("country").strip(),
                "market_cap_usd_millions": float(match.group("market_cap_usd_millions").replace(",", "")),
                "source_line": line,
            }
        )

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("Could not parse any rows from the archived FT Global 500 PDF")

    frame = frame.sort_values("market_cap_rank", ascending=True, ignore_index=True)
    if expected_rows is not None and len(frame) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows in the FT Global 500 PDF, parsed {len(frame)}")

    frame["snapshot_date"] = FT_GLOBAL500_SNAPSHOT_DATE
    return frame[
        [
            "market_cap_rank",
            "previous_rank",
            "company_name",
            "country",
            "market_cap_usd_millions",
            "snapshot_date",
            "source_line",
        ]
    ]


def fetch_ft_snapshot_ranking(snapshot_year: int = 2005) -> pd.DataFrame:
    """Fetch the archived FT Global 500 ranking."""

    if snapshot_year == 2005:
        pdf_text = _extract_pdf_text(FT_GLOBAL500_PDF_URL)
        return parse_ft_global500_text(pdf_text)
    if snapshot_year == 2015:
        workbook_rows = _extract_workbook_rows(FT_GLOBAL500_2015_XLS_URL)
        return parse_ft_global500_workbook(workbook_rows)

    raise ValueError("Only the 2005 and 2015 archived FT Global 500 snapshots are supported.")


def build_company_code_lookup(max_pages: int = 10) -> pd.DataFrame:
    """Fetch current company names and codes to help resolve snapshot names."""

    ranking = fetch_market_cap_ranking(max_pages=max_pages, progress=True)
    if ranking.empty:
        raise ValueError("Current market-cap ranking is empty")

    lookup = ranking[["company_name", "company_code"]].dropna().copy()
    lookup["normalized_company_name"] = lookup["company_name"].map(normalize_company_name)
    lookup = lookup.drop_duplicates(subset=["normalized_company_name"], keep="first")
    return lookup.reset_index(drop=True)


def build_reference_universe(
    snapshot_frame: pd.DataFrame,
    company_code_lookup: pd.DataFrame,
    top_n: int = 500,
) -> pd.DataFrame:
    """Match the historical FT reference universe to reusable source symbols."""

    required_columns = {"market_cap_rank", "company_name", "country", "market_cap_usd_millions"}
    missing_columns = required_columns - set(snapshot_frame.columns)
    if missing_columns:
        raise ValueError(f"snapshot_frame is missing columns: {sorted(missing_columns)}")

    universe = snapshot_frame.copy()
    universe["normalized_company_name"] = universe["company_name"].map(normalize_company_name)

    lookup = company_code_lookup.copy()
    lookup["normalized_company_name"] = lookup["company_name"].map(normalize_company_name)
    merged = universe.merge(
        lookup[["normalized_company_name", "company_code"]],
        on="normalized_company_name",
        how="left",
    )

    merged["country_suffix"] = merged["country"].map(COUNTRY_SUFFIXES)
    merged["symbol"] = merged.apply(_format_symbol, axis=1)
    merged["source_symbol"] = merged.apply(_format_yahoo_symbol, axis=1)
    missing_source_mask = merged["source_symbol"].isna()
    if missing_source_mask.any():
        merged.loc[missing_source_mask, "source_symbol"] = merged.loc[
            missing_source_mask,
            ["company_name", "country"],
        ].apply(
            lambda row: _resolve_yahoo_symbol(str(row["company_name"]), str(row["country"])),
            axis=1,
        )
    merged["source_status"] = merged.apply(
        lambda row: (
            "matched"
            if pd.notna(row["symbol"])
            else ("resolved_symbol" if pd.notna(row["source_symbol"]) else "missing_symbol")
        ),
        axis=1,
    )

    merged = merged.sort_values(["market_cap_rank", "company_name"], ascending=[True, True], ignore_index=True)
    selected = merged.head(top_n).copy()
    return selected[
        [
            "market_cap_rank",
            "previous_rank",
            "company_name",
            "country",
            "market_cap_usd_millions",
            "company_code",
            "symbol",
            "source_symbol",
            "source_status",
            "snapshot_date",
            "source_line",
        ]
    ]


def _format_symbol(row: pd.Series) -> str | pd.NA:
    """Build a vendor-style symbol from a code and country suffix."""

    company_code = row.get("company_code")
    country_suffix = row.get("country_suffix")
    if pd.isna(company_code) or pd.isna(country_suffix):
        return pd.NA

    code = str(company_code).strip().upper()
    if not code:
        return pd.NA
    if "." in code:
        return code
    return f"{code}.{country_suffix}"


def _format_yahoo_symbol(row: pd.Series) -> str | pd.NA:
    """Build a Yahoo Finance symbol from a code and country suffix."""

    display_symbol = row.get("symbol")
    if pd.isna(display_symbol):
        return pd.NA

    cleaned = str(display_symbol).strip().upper()
    if not cleaned:
        return pd.NA

    if "." not in cleaned:
        return cleaned.replace(".", "-")

    base, suffix = cleaned.rsplit(".", 1)
    yahoo_suffix = YAHOO_EXCHANGE_SUFFIXES.get(suffix)
    if yahoo_suffix is None:
        return pd.NA
    base = base.replace(".", "-")
    if yahoo_suffix == "":
        return base
    return f"{base}.{yahoo_suffix}"


def _get_yfinance_module():
    """Import yfinance lazily so this module stays importable without it."""

    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - dependency setup issue
        raise RuntimeError(
            "yfinance is required to resolve unresolved historical ticker symbols. "
            "Run this workflow via `uv run --with yfinance ...`."
        ) from exc

    return yf


def _resolve_yahoo_symbol(company_name: str, country: str) -> str | pd.NA:
    """Resolve a historical company name to a likely Yahoo Finance ticker."""

    country_suffix = COUNTRY_SUFFIXES.get(country)
    if country_suffix is None:
        return pd.NA

    def split_token(token: str) -> list[str]:
        pieces = re.findall(
            r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|\d+",
            token,
        )
        return pieces or [token]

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

    raw_tokens = re.findall(r"[A-Za-z0-9]+", str(company_name).replace("&", " and "))
    split_words: list[str] = []
    for token in raw_tokens:
        split_words.extend(split_token(token))

    cleaned_words = [word for word in split_words if word.lower() not in stopwords]
    queries: list[str] = []
    if cleaned_words:
        queries.append(" ".join(cleaned_words))
        queries.append("".join(cleaned_words))

    acronym = "".join(word[0] for word in cleaned_words if word)
    if len(acronym) >= 2:
        queries.append(acronym.upper())

    yf = _get_yfinance_module()
    for query in dict.fromkeys(query.strip() for query in queries if query.strip()):
        try:
            search = yf.Search(query)
        except Exception:  # pragma: no cover - runtime/network dependent
            continue

        best_symbol = None
        best_score = 0
        for quote in getattr(search, "quotes", []) or []:
            if quote.get("quoteType") != "EQUITY":
                continue
            symbol = str(quote.get("symbol") or "").upper().strip()
            if not symbol:
                continue
            score = 0
            if country_suffix == "US":
                if "." not in symbol:
                    score = 100
                elif symbol.endswith(".US"):
                    score = 90
            else:
                expected_suffix = YAHOO_EXCHANGE_SUFFIXES.get(country_suffix)
                if expected_suffix and symbol.endswith(f".{expected_suffix}"):
                    score = 100
            if score > best_score:
                best_score = score
                best_symbol = symbol

        if best_symbol is not None:
            return best_symbol

    return pd.NA


def save_reference_universe(universe: pd.DataFrame, output_path: Path) -> None:
    """Save the historical reference universe as CSV."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    universe.to_csv(output_path, index=False)
