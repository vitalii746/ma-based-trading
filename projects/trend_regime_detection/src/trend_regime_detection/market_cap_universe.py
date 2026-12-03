"""Helpers for building a market-cap ranked symbol universe."""

from __future__ import annotations

import re
from urllib.request import Request, urlopen

import pandas as pd


MARKET_CAP_RANKING_URL = "https://companiesmarketcap.com/"
DEFAULT_USER_AGENT = "Mozilla/5.0"

SYMBOL_CODE_ALIASES = {
    "BF.B": "BF-B",
    "BRK.B": "BRK-B",
    "CDAY": "DAY",
    "FI": "FISV",
    "FOXA": "FOX",
    "MMC": "MRSH",
    "NWSA": "NWS",
    "PEAK": "DOC",
    "WRK": "SW",
    "GOOGL": "GOOG",
}

_TABLE_BODY_RE = re.compile(r"<tbody>(.*?)</tbody>", re.S)
_ROW_RE = re.compile(r"<tr>(.*?)</tr>", re.S)
_GLOBAL_RANK_RE = re.compile(r'class="rank-td td-right" data-sort="(\d+)"[^>]*>(\d+)</td>')
_COMPANY_NAME_RE = re.compile(r'<div class="company-name">([^<]+)</div>')
_COMPANY_CODE_RE = re.compile(r'<div class="company-code"><span class="rank d-none"></span>([^<]+)</div>')
_MARKET_CAP_RE = re.compile(
    r'class="td-right" data-sort="(\d+)"><span class="currency-symbol-left">\$</span>'
)


def normalize_market_cap_symbol(symbol: str) -> str:
    """Return the CompaniesMarketCap ticker code for one repo symbol."""

    if symbol.endswith(".US"):
        symbol = symbol[:-3]
    return SYMBOL_CODE_ALIASES.get(symbol, symbol)


def parse_market_cap_page(html: str, source_url: str) -> pd.DataFrame:
    """Parse one CompaniesMarketCap page into a tabular market-cap frame."""

    tbody_match = _TABLE_BODY_RE.search(html)
    if not tbody_match:
        return pd.DataFrame(
            columns=[
                "source_url",
                "market_cap_global_rank",
                "company_name",
                "company_code",
                "market_cap_usd",
            ]
        )

    rows: list[dict[str, object]] = []
    for row_html in _ROW_RE.findall(tbody_match.group(1)):
        global_rank_match = _GLOBAL_RANK_RE.search(row_html)
        company_name_match = _COMPANY_NAME_RE.search(row_html)
        company_code_match = _COMPANY_CODE_RE.search(row_html)
        market_cap_match = _MARKET_CAP_RE.search(row_html)
        if not (
            global_rank_match
            and company_name_match
            and company_code_match
            and market_cap_match
        ):
            continue

        rows.append(
            {
                "source_url": source_url,
                "market_cap_global_rank": int(global_rank_match.group(1)),
                "company_name": company_name_match.group(1).strip(),
                "company_code": company_code_match.group(1).strip(),
                "market_cap_usd": int(market_cap_match.group(1)),
            }
        )

    return pd.DataFrame(rows)


def fetch_market_cap_ranking(
    max_pages: int | None = None,
    user_agent: str = DEFAULT_USER_AGENT,
    required_company_codes: set[str] | None = None,
    progress: bool = False,
) -> pd.DataFrame:
    """Fetch the current global market-cap ranking table from CompaniesMarketCap."""

    all_pages: list[pd.DataFrame] = []
    page_number = 1
    seen_company_codes: set[str] = set()

    while True:
        page_url = (
            MARKET_CAP_RANKING_URL
            if page_number == 1
            else f"{MARKET_CAP_RANKING_URL}?page={page_number}"
        )
        if progress:
            print(f"Fetching market-cap page {page_number}", flush=True)
        request = Request(page_url, headers={"User-Agent": user_agent})
        html = urlopen(request, timeout=30).read().decode("utf-8", "ignore")
        page_frame = parse_market_cap_page(html, page_url)
        if page_frame.empty:
            break
        all_pages.append(page_frame)
        seen_company_codes.update(page_frame["company_code"].astype(str))
        if max_pages is not None and page_number >= max_pages:
            break
        if required_company_codes is not None and required_company_codes.issubset(seen_company_codes):
            break
        page_number += 1

    if not all_pages:
        return pd.DataFrame(
            columns=[
                "source_url",
                "market_cap_global_rank",
                "company_name",
                "company_code",
                "market_cap_usd",
            ]
        )

    if progress:
        print(f"Fetched {page_number} market-cap pages", flush=True)
    return pd.concat(all_pages, ignore_index=True)


def build_market_cap_universe(
    available_symbols: list[str],
    market_cap_ranking: pd.DataFrame,
) -> pd.DataFrame:
    """Match the available repo symbols to the fetched market-cap ranking."""

    if market_cap_ranking.empty:
        raise ValueError("market_cap_ranking is empty")

    normalized = pd.DataFrame(
        {
            "symbol": available_symbols,
            "company_code": [normalize_market_cap_symbol(symbol) for symbol in available_symbols],
        }
    )
    merged = normalized.merge(
        market_cap_ranking[[
            "market_cap_global_rank",
            "company_code",
            "company_name",
            "market_cap_usd",
            "source_url",
        ]],
        on="company_code",
        how="left",
    )

    ranked = merged.copy()
    ranked["market_cap_source_status"] = ranked["market_cap_usd"].apply(
        lambda value: "available" if pd.notna(value) else "missing"
    )
    ranked["market_cap_available"] = ranked["market_cap_usd"].notna()
    ranked = ranked.sort_values(
        ["market_cap_available", "market_cap_usd", "symbol"],
        ascending=[False, False, True],
        ignore_index=True,
        na_position="last",
    ).copy()
    ranked["market_cap_rank"] = ranked.index + 1
    return ranked[
        [
            "symbol",
            "company_code",
            "company_name",
            "market_cap_usd",
            "market_cap_rank",
            "market_cap_available",
            "market_cap_source_status",
            "market_cap_global_rank",
            "source_url",
        ]
    ]
