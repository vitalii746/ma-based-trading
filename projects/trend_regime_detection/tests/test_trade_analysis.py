import sys
from pathlib import Path
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trend_regime_detection.trade_analysis import (
    build_long_trade_ledger,
    simulate_capital_constrained_long_portfolios,
    simulate_taxed_capital_constrained_long_portfolios,
    summarize_long_trades,
)


class LongTradeAnalysisTests(unittest.TestCase):
    def test_long_trade_opens_and_closes_on_next_open(self) -> None:
        frame = pd.DataFrame(
            {
                "datetime": pd.date_range("2024-01-01", periods=4, freq="D"),
                "open": [10.0, 11.0, 12.0, 13.0],
                "high": [10.0, 11.5, 12.5, 13.5],
                "low": [10.0, 10.5, 11.5, 12.5],
                "close": [10.0, 11.0, 12.0, 13.0],
                "ma_2": [10.0, 10.0, 10.0, 10.0],
                "signal": ["buy", "hold", "sell", "hold"],
            }
        )

        trades = build_long_trade_ledger(
            frame,
            signal_value_column="ma_2",
            leverage=3.0,
            fee=0.0,
        )

        self.assertEqual(len(trades), 1)
        trade = trades.iloc[0]
        self.assertEqual(trade["entry_time"], "2024-01-02 00:00:00")
        self.assertEqual(trade["exit_time"], "2024-01-04 00:00:00")
        self.assertEqual(trade["exit_reason"], "sell_signal")
        self.assertEqual(trade["entry_price"], 11.0)
        self.assertEqual(trade["exit_price"], 13.0)
        self.assertAlmostEqual(trade["trade_return_pct"], ((13.0 / 11.0) - 1) * 300, places=4)
        self.assertEqual(trade["trade_capital_usd"], 10_000.0)
        self.assertAlmostEqual(
            trade["trade_pnl_usd"],
            trade["trade_return_pct"] / 100 * 10_000.0,
            places=2,
        )
        self.assertEqual(trade["funding_cost_pct"], 0.0)

    def test_long_trade_knocks_out_when_low_touches_liquidation_level(self) -> None:
        frame = pd.DataFrame(
            {
                "datetime": pd.date_range("2024-01-01", periods=3, freq="D"),
                "open": [100.0, 100.0, 100.0],
                "high": [100.0, 101.0, 100.0],
                "low": [100.0, 60.0, 100.0],
                "close": [100.0, 90.0, 100.0],
                "ma_2": [100.0, 100.0, 100.0],
                "signal": ["buy", "hold", "hold"],
            }
        )

        trades = build_long_trade_ledger(
            frame,
            signal_value_column="ma_2",
            leverage=3.0,
            fee=0.0,
        )

        self.assertEqual(len(trades), 1)
        trade = trades.iloc[0]
        self.assertEqual(trade["exit_reason"], "knockout")
        self.assertTrue(trade["knocked_out"])
        self.assertAlmostEqual(trade["knockout_price"], 100.0 * (1 - 1 / 3), places=6)
        self.assertEqual(trade["trade_return_pct"], -100.0)
        self.assertEqual(trade["trade_pnl_usd"], -10_000.0)

    def test_long_trade_fee_is_charged_on_allocated_capital_not_leveraged_notional(self) -> None:
        frame = pd.DataFrame(
            {
                "datetime": pd.date_range("2024-01-01", periods=4, freq="D"),
                "open": [100.0, 100.0, 120.0, 120.0],
                "high": [100.0, 110.0, 120.0, 120.0],
                "low": [100.0, 95.0, 120.0, 120.0],
                "close": [100.0, 110.0, 120.0, 120.0],
                "ma_2": [100.0, 100.0, 100.0, 100.0],
                "signal": ["buy", "sell", "hold", "hold"],
            }
        )

        trades = build_long_trade_ledger(
            frame,
            signal_value_column="ma_2",
            leverage=10.0,
            fee=0.003,
        )

        trade = trades.iloc[0]
        self.assertEqual(trade["entry_price"], 100.0)
        self.assertEqual(trade["exit_price"], 120.0)
        self.assertEqual(trade["gross_leveraged_return_pct"], 200.0)
        self.assertEqual(trade["fee_cost_pct"], 0.6)
        self.assertEqual(trade["trade_return_pct"], 199.4)

    def test_long_trade_summary_uses_total_pnl_as_main_kpi(self) -> None:
        trades = pd.DataFrame(
            [
                {
                    "symbol": "AAA.US",
                    "timeframe": "1d",
                    "ma_window": 50,
                    "threshold_pct": 5.0,
                    "leverage": 3.0,
                    "fee": 0.0,
                    "funding_rate_per_day": 0.0,
                    "trade_capital_usd": 10_000.0,
                    "trade_return_pct": 10.0,
                    "trade_pnl_usd": 1_000.0,
                    "duration_days": 2.0,
                    "return_per_day_pct": 5.0,
                    "max_adverse_excursion_pct": 1.0,
                    "max_favorable_excursion_pct": 4.0,
                    "knocked_out": False,
                },
                {
                    "symbol": "BBB.US",
                    "timeframe": "1d",
                    "ma_window": 50,
                    "threshold_pct": 5.0,
                    "leverage": 3.0,
                    "fee": 0.0,
                    "funding_rate_per_day": 0.0,
                    "trade_capital_usd": 10_000.0,
                    "trade_return_pct": -100.0,
                    "trade_pnl_usd": -10_000.0,
                    "duration_days": 1.0,
                    "return_per_day_pct": -100.0,
                    "max_adverse_excursion_pct": 34.0,
                    "max_favorable_excursion_pct": 1.0,
                    "knocked_out": True,
                },
            ]
        )

        summary = summarize_long_trades(trades)

        self.assertEqual(len(summary), 1)
        row = summary.iloc[0]
        self.assertEqual(row["trade_capital_usd"], 10_000.0)
        self.assertEqual(row["total_pnl_usd"], -9_000.0)
        self.assertEqual(row["avg_pnl_usd"], -4_500.0)
        self.assertEqual(row["avg_trade_return_pct"], -45.0)
        self.assertEqual(row["median_trade_return_pct"], -45.0)
        self.assertEqual(row["win_rate_pct"], 50.0)
        self.assertEqual(row["knockout_rate_pct"], 50.0)
        self.assertEqual(row["trades"], 2)
        self.assertEqual(row["symbols_tested"], 2)

    def test_capital_constrained_portfolio_uses_percent_of_available_cash(self) -> None:
        trades = pd.DataFrame(
            [
                {
                    "symbol": "AAA.US",
                    "timeframe": "1d",
                    "ma_window": 50,
                    "threshold_pct": 5.0,
                    "leverage": 5.0,
                    "fee": 0.0,
                    "funding_rate_per_day": 0.0,
                    "entry_time": "2024-01-01 00:00:00",
                    "exit_time": "2024-01-03 00:00:00",
                    "exit_reason": "sell_signal",
                    "trade_return_pct": 100.0,
                    "knocked_out": False,
                },
                {
                    "symbol": "BBB.US",
                    "timeframe": "1d",
                    "ma_window": 50,
                    "threshold_pct": 5.0,
                    "leverage": 5.0,
                    "fee": 0.0,
                    "funding_rate_per_day": 0.0,
                    "entry_time": "2024-01-02 00:00:00",
                    "exit_time": "2024-01-04 00:00:00",
                    "exit_reason": "knockout",
                    "trade_return_pct": -100.0,
                    "knocked_out": True,
                },
            ]
        )

        trade_rows, summary = simulate_capital_constrained_long_portfolios(
            trades,
            initial_cash_usd=1_000.0,
            allocation_fraction=0.10,
        )

        self.assertEqual(len(trade_rows), 2)
        self.assertEqual(list(trade_rows["allocation_usd"]), [100.0, 90.0])
        self.assertEqual(list(trade_rows["realized_pnl_usd"]), [100.0, -90.0])

        row = summary.iloc[0]
        self.assertEqual(row["final_portfolio_usd"], 1_010.0)
        self.assertEqual(row["total_pnl_usd"], 10.0)
        self.assertEqual(row["total_return_pct"], 1.0)
        self.assertEqual(row["completed_trades"], 2)
        self.assertEqual(row["max_concurrent_positions"], 2)
        self.assertEqual(row["knockout_rate_pct"], 50.0)

    def test_capital_constrained_portfolio_handles_same_timestamp_entry_and_exit(self) -> None:
        trades = pd.DataFrame(
            [
                {
                    "symbol": "AAA.US",
                    "timeframe": "1d",
                    "ma_window": 50,
                    "threshold_pct": 5.0,
                    "leverage": 5.0,
                    "fee": 0.0,
                    "funding_rate_per_day": 0.0,
                    "entry_time": "2024-01-01 00:00:00",
                    "exit_time": "2024-01-01 00:00:00",
                    "exit_reason": "knockout",
                    "trade_return_pct": -100.0,
                    "knocked_out": True,
                },
            ]
        )

        trade_rows, summary = simulate_capital_constrained_long_portfolios(
            trades,
            initial_cash_usd=1_000.0,
            allocation_fraction=0.10,
        )

        self.assertEqual(len(trade_rows), 1)
        self.assertEqual(trade_rows.iloc[0]["allocation_usd"], 100.0)
        self.assertEqual(trade_rows.iloc[0]["realized_pnl_usd"], -100.0)
        self.assertEqual(summary.iloc[0]["final_portfolio_usd"], 900.0)

    def test_taxed_portfolio_deducts_annual_tax_before_next_year(self) -> None:
        trades = pd.DataFrame(
            [
                {
                    "symbol": "AAA.US",
                    "timeframe": "1d",
                    "ma_window": 50,
                    "threshold_pct": 5.0,
                    "leverage": 5.0,
                    "fee": 0.0,
                    "funding_rate_per_day": 0.0,
                    "entry_time": "2024-01-01 00:00:00",
                    "exit_time": "2024-01-02 00:00:00",
                    "exit_reason": "sell_signal",
                    "trade_return_pct": 100.0,
                    "knocked_out": False,
                },
                {
                    "symbol": "AAA.US",
                    "timeframe": "1d",
                    "ma_window": 50,
                    "threshold_pct": 5.0,
                    "leverage": 5.0,
                    "fee": 0.0,
                    "funding_rate_per_day": 0.0,
                    "entry_time": "2025-01-01 00:00:00",
                    "exit_time": "2025-01-02 00:00:00",
                    "exit_reason": "sell_signal",
                    "trade_return_pct": 100.0,
                    "knocked_out": False,
                },
            ]
        )

        trade_rows, annual_rows, summary = simulate_taxed_capital_constrained_long_portfolios(
            trades,
            initial_cash_usd=1_000.0,
            allocation_fraction=0.50,
            tax_rate=0.25,
            annual_allowance_eur=100.0,
        )

        self.assertEqual(list(trade_rows["allocation_usd"]), [500.0, 700.0])
        self.assertEqual(list(annual_rows["tax_due_usd"]), [100.0, 150.0])
        row = summary.iloc[0]
        self.assertEqual(row["gross_realized_pnl_usd"], 1200.0)
        self.assertEqual(row["total_tax_paid_usd"], 250.0)
        self.assertEqual(row["final_portfolio_after_tax_usd"], 1950.0)

    def test_taxed_portfolio_carries_losses_into_next_year(self) -> None:
        trades = pd.DataFrame(
            [
                {
                    "symbol": "AAA.US",
                    "timeframe": "1d",
                    "ma_window": 50,
                    "threshold_pct": 5.0,
                    "leverage": 5.0,
                    "fee": 0.0,
                    "funding_rate_per_day": 0.0,
                    "entry_time": "2024-01-01 00:00:00",
                    "exit_time": "2024-01-02 00:00:00",
                    "exit_reason": "knockout",
                    "trade_return_pct": -100.0,
                    "knocked_out": True,
                },
                {
                    "symbol": "AAA.US",
                    "timeframe": "1d",
                    "ma_window": 50,
                    "threshold_pct": 5.0,
                    "leverage": 5.0,
                    "fee": 0.0,
                    "funding_rate_per_day": 0.0,
                    "entry_time": "2025-01-01 00:00:00",
                    "exit_time": "2025-01-02 00:00:00",
                    "exit_reason": "sell_signal",
                    "trade_return_pct": 100.0,
                    "knocked_out": False,
                },
            ]
        )

        _, annual_rows, summary = simulate_taxed_capital_constrained_long_portfolios(
            trades,
            initial_cash_usd=1_000.0,
            allocation_fraction=0.10,
            tax_rate=0.25,
            annual_allowance_eur=10.0,
        )

        self.assertEqual(list(annual_rows["loss_carryforward_out_usd"]), [-100.0, -10.0])
        self.assertEqual(list(annual_rows["taxable_profit_usd"]), [0.0, 0.0])
        self.assertEqual(summary.iloc[0]["total_tax_paid_usd"], 0.0)


if __name__ == "__main__":
    unittest.main()
