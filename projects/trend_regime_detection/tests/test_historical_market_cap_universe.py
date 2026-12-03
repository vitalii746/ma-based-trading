import sys
from pathlib import Path
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trend_regime_detection.ft_global500_universe import (  # noqa: E402
    build_reference_universe,
    normalize_company_name,
    parse_ft_global500_text,
    parse_ft_global500_workbook,
)


class HistoricalMarketCapUniverseTests(unittest.TestCase):
    def test_normalize_company_name(self) -> None:
        self.assertEqual(normalize_company_name("General Electric Co."), "generalelectric")
        self.assertEqual(normalize_company_name("Royal Dutch Shell plc"), "royaldutchshell")

    def test_parse_ft_global500_text_extracts_rows(self) -> None:
        text = """
        Global 500 2005
        1 1 General Electric US 382,233.1 Diversified industrial 151,299.0 36.1 22.5 2.3 31/12/2004
        121 121 Carnival Corporation US/UK 44,262.4 Leisure & hotels 9,727.0 51.8 22.4 1.0 30/11/2004
        454 PTT Thailand 13,802.1 Oil & gas 1,221.6 4.9 7.9 4.7 31/12/2004
        500 Synthes Switzerland 12,783.3 Health 1,779.3 111.2 39.3 0.5 31/12/2004
        """
        frame = parse_ft_global500_text(text, expected_rows=None)
        self.assertEqual(list(frame["market_cap_rank"]), [1, 121, 454, 500])
        self.assertEqual(frame.loc[0, "previous_rank"], 1)
        self.assertEqual(frame.loc[1, "previous_rank"], 121)
        self.assertTrue(pd.isna(frame.loc[2, "previous_rank"]))
        self.assertTrue(pd.isna(frame.loc[3, "previous_rank"]))
        self.assertEqual(
            list(frame["company_name"]),
            ["General Electric", "Carnival Corporation", "PTT", "Synthes"],
        )
        self.assertEqual(list(frame["country"]), ["US", "US/UK", "Thailand", "Switzerland"])
        self.assertEqual(list(frame["market_cap_usd_millions"]), [382233.1, 44262.4, 13802.1, 12783.3])

    def test_parse_ft_global500_workbook_extracts_rows(self) -> None:
        workbook_rows = [
            ["FT Global 500 2015", "", "", "", ""],
            ["Market values and prices at 31 March 2015", "", "", "", ""],
            ["", "", "", "", ""],
            ["", "", "", "", ""],
            [
                "Global rank 2015",
                "Global rank 2014",
                "Company",
                "Country",
                "Market value $m",
                "Sector",
                "Turnover $m",
                "Net income $m",
                "Total assets $m",
                "Employees",
                "Price $",
                "P/e ratio",
                "Dividend yield (%)",
                "Year End",
            ],
            [1, 1, "Apple", "US", 724773.1, "Technology hardware & equipment", 182795.0, 39510.0, 231839.0, 92600.0, 124.43, 19.291472868217056, 1.4546331270593909, 41909.0],
            [2, 2, "Exxon Mobil", "US", 356548.7, "Oil & gas producers", 364763.0, 32520.0, 349493.0, 75300.0, 85.0, 11.198945981554678, 3.1764705882352944, 42004.0],
        ]

        frame = parse_ft_global500_workbook(workbook_rows)
        self.assertEqual(list(frame["market_cap_rank"]), [1, 2])
        self.assertEqual(list(frame["previous_rank"]), [1, 2])
        self.assertEqual(list(frame["company_name"]), ["Apple", "Exxon Mobil"])
        self.assertEqual(list(frame["country"]), ["US", "US"])
        self.assertEqual(list(frame["market_cap_usd_millions"]), [724773.1, 356548.7])
        self.assertEqual(frame.loc[0, "snapshot_date"], pd.Timestamp("2015-03-31"))
        self.assertIn("Apple", frame.loc[0, "source_line"])

    def test_build_reference_universe_resolves_symbols(self) -> None:
        snapshot = pd.DataFrame(
            {
                "market_cap_rank": [1, 2, 3],
                "previous_rank": [1, 3, 10],
                "company_name": ["General Electric", "ExxonMobil", "Deutsche Telekom"],
                "country": ["US", "US", "Germany"],
                "market_cap_usd_millions": [382233.0, 380567.0, 100000.0],
                "snapshot_date": [pd.Timestamp("2005-03-31")] * 3,
                "source_line": ["1 1 General Electric US 382,233.1 ..."] * 3,
            }
        )
        lookup = pd.DataFrame(
            {
                "company_name": ["General Electric Company", "Exxon Mobil", "Deutsche Telekom AG"],
                "company_code": ["GE", "XOM", "DTE"],
            }
        )
        universe = build_reference_universe(snapshot, lookup, top_n=3)
        self.assertEqual(list(universe["symbol"]), ["GE.US", "XOM.US", "DTE.DE"])
        self.assertEqual(list(universe["source_symbol"]), ["GE", "XOM", "DTE.DE"])
        self.assertEqual(list(universe["source_status"]), ["matched", "matched", "matched"])


if __name__ == "__main__":
    unittest.main()
