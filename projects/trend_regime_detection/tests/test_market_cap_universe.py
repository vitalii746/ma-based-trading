import sys
from pathlib import Path
import unittest

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from trend_regime_detection.market_cap_universe import (  # noqa: E402
    build_market_cap_universe,
    normalize_market_cap_symbol,
    parse_market_cap_page,
)


class MarketCapUniverseTests(unittest.TestCase):
    def test_normalize_market_cap_symbol_strips_us_suffix(self) -> None:
        self.assertEqual(normalize_market_cap_symbol("BRK.B.US"), "BRK-B")
        self.assertEqual(normalize_market_cap_symbol("MSFT.US"), "MSFT")
        self.assertEqual(normalize_market_cap_symbol("TSLA"), "TSLA")
        self.assertEqual(normalize_market_cap_symbol("GOOGL.US"), "GOOG")
        self.assertEqual(normalize_market_cap_symbol("BF.B.US"), "BF-B")

    def test_parse_market_cap_page_extracts_company_rows(self) -> None:
        html = """
        <html><body>
        <table>
        <tbody>
        <tr><td class="fav"><img alt="favorite icon" src="/img/fav.svg?v2" data-type="company" data-id="29"></td><td class="rank-td td-right" data-sort="1">1</td><td class="name-td"><div class="logo-container"></div><div class="name-div"><a href="/nvidia/marketcap/"><div class="company-name">NVIDIA</div><div class="company-code"><span class="rank d-none"></span>NVDA</div></a></div></td><td class="td-right" data-sort="5057949990912"><span class="currency-symbol-left">$</span>5.057 T</td><td class="td-right" data-sort="20882.5">$208.82</td></tr>
        <tr><td class="fav"><img alt="favorite icon" src="/img/fav.svg?v2" data-type="company" data-id="30"></td><td class="rank-td td-right" data-sort="2">2</td><td class="name-td"><div class="logo-container"></div><div class="name-div"><a href="/apple/marketcap/"><div class="company-name">Apple</div><div class="company-code"><span class="rank d-none"></span>AAPL</div></a></div></td><td class="td-right" data-sort="3000000000000"><span class="currency-symbol-left">$</span>3.000 T</td><td class="td-right" data-sort="198.00">$198.00</td></tr>
        </tbody>
        </table>
        </body></html>
        """

        frame = parse_market_cap_page(html, "https://example.test/page")
        self.assertEqual(list(frame["company_code"]), ["NVDA", "AAPL"])
        self.assertEqual(list(frame["market_cap_global_rank"]), [1, 2])
        self.assertEqual(list(frame["market_cap_usd"]), [5057949990912, 3000000000000])

    def test_build_market_cap_universe_ranks_selected_symbols(self) -> None:
        market_cap_ranking = pd.DataFrame(
            [
                {
                    "market_cap_global_rank": 2,
                    "company_code": "AAPL",
                    "company_name": "Apple",
                    "market_cap_usd": 3_000_000_000_000,
                    "source_url": "https://example.test/page",
                },
                {
                    "market_cap_global_rank": 3,
                    "company_code": "MSFT",
                    "company_name": "Microsoft",
                    "market_cap_usd": 2_500_000_000_000,
                    "source_url": "https://example.test/page",
                },
                {
                    "market_cap_global_rank": 4,
                    "company_code": "BRK-B",
                    "company_name": "Berkshire Hathaway",
                    "market_cap_usd": 900_000_000_000,
                    "source_url": "https://example.test/page",
                },
            ]
        )

        universe = build_market_cap_universe(
            ["MSFT.US", "BRK.B.US", "AAPL.US"],
            market_cap_ranking,
        )

        self.assertEqual(list(universe["symbol"]), ["AAPL.US", "MSFT.US", "BRK.B.US"])
        self.assertEqual(list(universe["market_cap_rank"]), [1, 2, 3])
        self.assertEqual(list(universe["company_code"]), ["AAPL", "MSFT", "BRK-B"])


if __name__ == "__main__":
    unittest.main()
