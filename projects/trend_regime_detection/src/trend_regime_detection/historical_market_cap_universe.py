"""Build a historical market-cap universe from a dated public snapshot."""

from __future__ import annotations

import html as html_lib
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

from trend_regime_detection.market_cap_universe import fetch_market_cap_ranking


FT_PUBLIC_CORPORATIONS_URL = "https://en.wikipedia.org/wiki/List_of_public_corporations_by_market_capitalization"
DEFAULT_SNAPSHOT_YEAR = 2005
DEFAULT_USER_AGENT = "Mozilla/5.0"

COUNTRY_SUFFIXES = {
    "United States": "US",
    "United Kingdom": "UK",
    "Netherlands": "NL",
    "Germany": "DE",
    "Japan": "JP",
    "France": "FR",
    "Switzerland": "CH",
    "Canada": "CA",
    "China": "CN",
    "Russia": "RU",
    "South Korea": "KR",
    "Taiwan": "TW",
    "Australia": "AU",
    "Hong Kong": "HK",
    "Spain": "ES",
    "Italy": "IT",
    "India": "IN",
    "Brazil": "BR",
    "Ireland": "IE",
    "Sweden": "SE",
    "Denmark": "DK",
    "Finland": "FI",
    "Belgium": "BE",
    "Norway": "NO",
    "Saudi Arabia": "SA",
    "Singapore": "SG",
    "Mexico": "MX",
    "South Africa": "ZA",
    "Israel": "IL",
    "Austria": "AT",
    "Luxembourg": "LU",
    "New Zealand": "NZ",
    "Turkey": "TR",
    "United Arab Emirates": "AE",
    "Malaysia": "MY",
    "Thailand": "TH",
}

_CITATION_RE = re.compile(r"\[[^\]]*\]")


class _HistoricalSnapshotParser(HTMLParser):
    """Extract the first table after a heading that matches a snapshot year."""

    def __init__(self, snapshot_year: int) -> None:
        super().__init__()
        self.snapshot_year = str(snapshot_year)
        self.in_heading_tag = False
        self.heading_text = ""
        self.found_heading = False
        self.collecting_table = False
        self.current_row: list[str] = []
        self.current_cell = ""
        self.current_cell_tag: str | None = None
        self.rows: list[list[str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {key: value for key, value in attrs}

        if (
            not self.collecting_table
            and tag == "span"
            and attr_map.get("id") == self.snapshot_year
            and (attr_map.get("class") or "").find("mw-headline") != -1
        ):
            self.found_heading = True

        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"} and not self.collecting_table:
            self.in_heading_tag = True
            self.heading_text = ""
            return

        if self.found_heading and tag == "table" and not self.collecting_table:
            self.collecting_table = True
            return

        if self.collecting_table and tag == "tr":
            self.current_row = []
            return

        if self.collecting_table and tag in {"td", "th"}:
            self.current_cell = ""
            self.current_cell_tag = tag
            return

    def handle_endtag(self, tag: str) -> None:
        if self.in_heading_tag and tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            heading_text = " ".join(self.heading_text.split())
            if heading_text == self.snapshot_year:
                self.found_heading = True
            self.in_heading_tag = False
            return

        if self.collecting_table and tag in {"td", "th"} and self.current_cell_tag == tag:
            cell_text = _CITATION_RE.sub("", self.current_cell)
            cell_text = " ".join(html_lib.unescape(cell_text).split())
            self.current_row.append(cell_text)
            self.current_cell = ""
            self.current_cell_tag = None
            return

        if self.collecting_table and tag == "tr":
            if self.current_row:
                self.rows.append(self.current_row)
            self.current_row = []
            return

        if self.collecting_table and tag == "table":
            self.collecting_table = False

    def handle_data(self, data: str) -> None:
        if self.in_heading_tag:
            self.heading_text += data
        elif self.collecting_table and self.current_cell_tag is not None:
            self.current_cell += data


def normalize_company_name(name: str) -> str:
    """Normalize a company name for merge/join purposes."""

    words = re.findall(r"[a-z0-9]+", html_lib.unescape(str(name)).lower().replace("&", " and "))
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
    }
    filtered = [word for word in words if word not in stopwords]
    return "".join(filtered)


def _strip_html(cell_html: str) -> str:
    """Normalize one table cell extracted from HTML."""

    text = _CITATION_RE.sub("", html_lib.unescape(cell_html))
    return " ".join(text.split())


def parse_ft_snapshot_html(html: str, snapshot_year: int = DEFAULT_SNAPSHOT_YEAR) -> pd.DataFrame:
    """Parse one FT public-corporations year table from Wikipedia HTML."""

    parser = _HistoricalSnapshotParser(snapshot_year)
    parser.feed(html)
    parser.close()

    if not parser.rows:
        return pd.DataFrame(
            columns=[
                "market_cap_rank",
                "company_name",
                "country",
                "primary_industry",
                "market_cap_usd_millions",
            ]
        )

    rows: list[dict[str, object]] = []
    for row_cells in parser.rows:
        if len(row_cells) < 5:
            continue
        cells = [_strip_html(cell) for cell in row_cells[:5]]
        if not cells[0].isdigit():
            continue
        rows.append(
            {
                "market_cap_rank": int(cells[0]),
                "company_name": cells[1],
                "country": cells[2],
                "primary_industry": cells[3],
                "market_cap_usd_millions": float(cells[4].replace(",", "")),
            }
        )

    return pd.DataFrame(rows)


def fetch_ft_snapshot_html(
    snapshot_year: int = DEFAULT_SNAPSHOT_YEAR,
    user_agent: str = DEFAULT_USER_AGENT,
) -> str:
    """Download the Wikipedia page that contains the historical market-cap table."""

    request = Request(FT_PUBLIC_CORPORATIONS_URL, headers={"User-Agent": user_agent})
    return urlopen(request, timeout=30).read().decode("utf-8", "ignore")


def fetch_ft_snapshot_ranking(snapshot_year: int = DEFAULT_SNAPSHOT_YEAR) -> pd.DataFrame:
    """Fetch and parse the dated market-cap snapshot."""

    html = fetch_ft_snapshot_html(snapshot_year=snapshot_year)
    frame = parse_ft_snapshot_html(html, snapshot_year=snapshot_year)
    if frame.empty:
        raise ValueError(f"Could not parse market-cap snapshot for year {snapshot_year}")
    return frame


def build_company_code_lookup(max_pages: int = 20) -> pd.DataFrame:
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
    """Match a historical market-cap snapshot to reusable source symbols."""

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
    merged["symbol"] = merged.apply(
        lambda row: f"{str(row['company_code']).upper()}.{row['country_suffix']}"
        if pd.notna(row["company_code"]) and pd.notna(row["country_suffix"])
        else pd.NA,
        axis=1,
    )
    merged["source_symbol"] = merged["symbol"].where(merged["symbol"].notna()).astype("string").str.lower()
    merged["source_status"] = merged.apply(
        lambda row: "matched" if pd.notna(row["symbol"]) else "missing_symbol",
        axis=1,
    )
    merged = merged.sort_values(["market_cap_rank", "company_name"], ascending=[True, True], ignore_index=True)
    selected = merged.head(top_n).copy()
    return selected[
        [
            "market_cap_rank",
            "company_name",
            "country",
            "primary_industry",
            "market_cap_usd_millions",
            "company_code",
            "symbol",
            "source_symbol",
            "source_status",
        ]
    ]


def save_reference_universe(universe: pd.DataFrame, output_path: Path) -> None:
    """Save the historical reference universe as CSV."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    universe.to_csv(output_path, index=False)
