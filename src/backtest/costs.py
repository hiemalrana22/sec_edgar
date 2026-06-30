"""
Transaction-cost model.

We charge a one-way cost of (commission/spread + slippage) basis points on every
trade. A position is opened at entry and closed at the horizon, so each name
incurs a round trip = 2 one-way costs. A dollar-neutral long/short book turns
over BOTH legs each rebalance, hence 4 one-way costs on the quoted spread.

Defaults (config): 10 bps commission/spread + 5 bps slippage = 15 bps one-way.
Skipping this is the single biggest way backtests lie; it is modeled explicitly.
"""
from __future__ import annotations

import config


def one_way_cost(cost_bps: float = config.TXN_COST_BPS,
                 slippage_bps: float = config.SLIPPAGE_BPS) -> float:
    return (cost_bps + slippage_bps) / 1e4


def long_short_cost(cost_bps: float = config.TXN_COST_BPS,
                    slippage_bps: float = config.SLIPPAGE_BPS) -> float:
    """Round-trip cost charged on a fully-rebalanced dollar-neutral L/S spread."""
    return 4.0 * one_way_cost(cost_bps, slippage_bps)


def long_only_cost(cost_bps: float = config.TXN_COST_BPS,
                   slippage_bps: float = config.SLIPPAGE_BPS) -> float:
    """Round-trip cost for a long-only book (enter + exit)."""
    return 2.0 * one_way_cost(cost_bps, slippage_bps)
