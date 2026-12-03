from trend_regime_detection.baseline import (
    build_cagr_baseline,
    build_equal_weight_buy_hold_baseline,
)
from trend_regime_detection.backtest import (
    run_symbol_backtests,
    run_symbol_long_trade_analysis,
    simulate_ma_long_trades,
    simulate_ma_strategy,
)
from trend_regime_detection.data_ingestion import list_symbols, load_symbol_history, resolve_data_source
from trend_regime_detection.engine import simulate_signal_strategy
from trend_regime_detection.signals import (
    add_threshold_signal,
    classify_trend,
    momentum,
    moving_average,
)
from trend_regime_detection.trade_analysis import (
    build_long_trade_ledger,
    simulate_capital_constrained_long_portfolios,
    simulate_taxed_capital_constrained_long_portfolios,
    summarize_long_trades,
)

__all__ = [
    "classify_trend",
    "momentum",
    "moving_average",
    "list_symbols",
    "load_symbol_history",
    "resolve_data_source",
    "build_cagr_baseline",
    "build_equal_weight_buy_hold_baseline",
    "add_threshold_signal",
    "simulate_signal_strategy",
    "simulate_ma_strategy",
    "run_symbol_backtests",
    "build_long_trade_ledger",
    "simulate_capital_constrained_long_portfolios",
    "simulate_taxed_capital_constrained_long_portfolios",
    "summarize_long_trades",
    "simulate_ma_long_trades",
    "run_symbol_long_trade_analysis",
]
