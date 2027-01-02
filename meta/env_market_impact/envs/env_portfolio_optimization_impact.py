"""
Portfolio Optimization Environment with Market Impact

This environment adapts the POE (Portfolio Optimization Environment) from
Costa & Costa (2023) to the FinRL-Meta framework, incorporating a realistic
market impact model while preserving the original reward function (log return)
and the weight-based action paradigm from the paper.

The impact model integration (permanent impact tracking, ``end_day()`` decay,
trade-level logging) and the runner interface (normalizer stubs, ``total_asset``,
``cash``, etc.) are added on top of the original formulation to enable
consistent backtesting and comparison against the stock-trading environment.

Accounting model
~~~~~~~~~~~~~~~~
The portfolio is tracked via explicit **cash** and **holdings** (share
counts).  Portfolio value is ``cash + sum(holdings * prices)`` using market
prices.  After each rebalancing step, *actual* weights are derived from
holdings so that the next step's price-variation correctly reflects the
real portfolio composition (not just the softmax target).

Reference:
    Costa, C., & Costa, A. (2023). POE: A General Portfolio Optimization
    Environment for FinRL. In Anais do II Brazilian Workshop on Artificial
    Intelligence in Finance (pp. 132-143). SBC.
    https://doi.org/10.5753/bwaif.2023.231144
"""

from __future__ import annotations

from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple

import gymnasium as gym
import numpy as np

from .impact_models import ACImpactModel
from .impact_models import BaselineImpactModel
from .impact_models import ImpactModel
from .impact_models import OWImpactModel
from .impact_models import SqrtImpactModel

EPS = 1e-8


class PortfolioOptimizationImpactEnv(gym.Env):
    """
    A portfolio optimization environment that incorporates market impact.

    Preserves the original Costa & Costa (2023) reward (log return) and the
    softmax weight-based action space, while adding:

    * Config-dict input (compatible with ``MarketDataPreparator``).
    * Pluggable ``ImpactModel`` with ``end_day()`` decay and permanent
      impact tracked via the model.
    * Holdings-based accounting: cash and share counts are tracked
      explicitly so that portfolio value and weights always reflect
      the actual post-trade composition.
    * Trade-level logging (POV, turnover percentile) for post-hoc analysis.
    * Normalizer-state stubs so the runner and Optuna scripts work unchanged.
    * ``total_asset`` / ``cash`` / ``time`` / ``max_step`` attributes
      expected by the backtesting pipeline.
    """

    metadata = {"render.modes": ["human"]}

    def __init__(
        self,
        config: Dict,
        initial_amount: float = 1e6,
        reward_scaling: float = 1.0,
        max_trade_volume_pct: float = 0.1,
        impact_model: Optional[ImpactModel] = None,
        initial_portfolio_state: Optional[Dict] = None,
    ) -> None:
        self.date_list = config["date_list"]
        price_array = config["price_array"]
        tech_array = config["tech_array"]
        self.volatility_array = config.get(
            "volatility_array", np.ones_like(price_array) * 0.02
        )
        self.volume_array = config.get("volume_array", np.ones_like(price_array) * 1e6)

        self.price_array = np.ascontiguousarray(price_array, dtype=np.float32)
        self.tech_array = np.ascontiguousarray(tech_array, dtype=np.float32) * (2.0**-7)

        prices_f64 = np.ascontiguousarray(self.price_array, dtype=np.float64)
        vol_f64 = np.ascontiguousarray(self.volatility_array, dtype=np.float64)
        volume_f64 = np.ascontiguousarray(self.volume_array, dtype=np.float64)

        valid_price = np.isfinite(prices_f64) & (prices_f64 > 0.0)
        self._all_pos_prices = bool(valid_price.all())
        self._prices_f64 = (
            prices_f64
            if self._all_pos_prices
            else np.where(valid_price, prices_f64, 0.0)
        )

        valid_vol = np.isfinite(vol_f64) & (vol_f64 >= 0.0)
        self._all_finite_vol = bool(valid_vol.all())
        self._vol_f64 = (
            vol_f64 if self._all_finite_vol else np.where(valid_vol, vol_f64, 0.0)
        )

        valid_volume = np.isfinite(volume_f64) & (volume_f64 > 0.0)
        self._all_pos_volume = bool(valid_volume.all())
        self._volume_f64 = (
            volume_f64
            if self._all_pos_volume
            else np.where(valid_volume, volume_f64, 0.0)
        )

        self.stock_dim = self.price_array.shape[1]
        self.stock_symbols = config["tic_list"]
        self._initial_amount = initial_amount
        self.initial_capital = initial_amount  # runner compatibility
        self._reward_scaling = reward_scaling
        self._max_trade_volume_pct = max_trade_volume_pct
        self.impact_model = (
            impact_model if impact_model is not None else SqrtImpactModel()
        )
        self.initial_portfolio_state = initial_portfolio_state

        self._has_try_batch_impact = self._supports_batch_impact(self.impact_model)
        self._symbol_indices: Optional[np.ndarray] = None
        self._bound_reset_gen: int = -1
        self._bind_impact_model()

        # Action: raw logits for (cash + N stocks) -> softmax
        action_space_dim = 1 + self.stock_dim
        self._action_space_dim = action_space_dim

        # State: [price_variation(N), current_weights(1+N),
        #         last_action(1+N), perm_impact(N), tech(T)]
        self._tech_dim = self.tech_array.shape[1]
        self._s_weights = self.stock_dim
        self._s_last_action = self._s_weights + action_space_dim
        self._s_perm = self._s_last_action + action_space_dim
        self._s_tech = self._s_perm + self.stock_dim
        self.state_dim = self._s_tech + self._tech_dim

        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.state_dim,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=0, high=1, shape=(action_space_dim,), dtype=np.float32
        )
        self.max_step = max(self.price_array.shape[0] - 1, 0)

    def _supports_batch_impact(self, model: ImpactModel) -> bool:
        mtype = type(model)
        if not (
            bool(getattr(model, "_supports_vectorized_batch", False))
            and mtype.try_apply_trades_batch is not ImpactModel.try_apply_trades_batch
            and mtype.preview_trades_batch is not ImpactModel.preview_trades_batch
            and hasattr(model, "register_symbols")
        ):
            return False
        for builtin_cls in (
            SqrtImpactModel,
            ACImpactModel,
            OWImpactModel,
            BaselineImpactModel,
        ):
            if isinstance(model, builtin_cls) and mtype is not builtin_cls:
                if mtype.apply_trade is not builtin_cls.apply_trade and (
                    mtype.preview_trades_batch
                    is getattr(builtin_cls, "preview_trades_batch", None)
                    or mtype.apply_trades_batch
                    is getattr(builtin_cls, "apply_trades_batch", None)
                    or mtype.try_apply_trades_batch
                    is getattr(builtin_cls, "try_apply_trades_batch", None)
                ):
                    return False
                break
        return True

    def _bind_impact_model(self) -> None:
        if self._has_try_batch_impact:
            gen = getattr(self.impact_model, "_reset_generation", 0)
            if (
                self._symbol_indices is None
                or gen != self._bound_reset_gen
                or len(self._symbol_indices) != self.stock_dim
            ):
                self._symbol_indices = self.impact_model.register_symbols(
                    self.stock_symbols
                )
                self._bound_reset_gen = getattr(
                    self.impact_model, "_reset_generation", 0
                )

    # ── Permanent impact helpers ──────────────────────────────────────

    def _get_perm_impact(self) -> np.ndarray:
        return self.impact_model.get_perm_state_array(self.stock_symbols)

    # ── Normalizer stubs (for runner compatibility) ───────────────────

    def get_normalizer_state(self) -> Optional[Dict]:
        return None

    def set_normalizer_state(self, state: Dict, freeze: bool = True) -> None:
        pass

    # ── Portfolio state transfer (train → OOS continuation) ────────────

    def get_portfolio_state(self) -> Dict:
        """Return current portfolio state for env-to-env transfer.

        Pass the returned dict as ``initial_portfolio_state`` when
        constructing the OOS environment so that the test run continues
        from the exact end-of-training cash and holdings.
        """
        return {
            "cash": self._cash_balance,
            "holdings": self.holdings.copy(),
        }

    # ── Turnover percentile helper ────────────────────────────────────

    def _calculate_turnover_percentiles(
        self, prices: np.ndarray, volumes: np.ndarray
    ) -> np.ndarray:
        gross_notional = prices * volumes
        n = len(gross_notional)
        if n <= 1:
            return np.full(n, 50.0)
        sorted_indices = np.argsort(gross_notional)
        ranks = np.empty_like(sorted_indices, dtype=float)
        ranks[sorted_indices] = np.arange(1, n + 1)
        return (ranks - 1) / (n - 1) * 100

    # ── Softmax normalisation (original paper, numerically stable) ────

    def _softmax_normalization(self, actions: np.ndarray) -> np.ndarray:
        """Normalizes the action vector using the softmax function."""
        act = np.asarray(actions, dtype=np.float64)
        if not np.isfinite(act).all():
            finite_mask = np.isfinite(act)
            fill = float(np.min(act[finite_mask])) if finite_mask.any() else 0.0
            act = np.where(finite_mask, act, fill)
        shifted = act - np.max(act)
        exp_actions = np.exp(shifted)
        return exp_actions / np.sum(exp_actions)

    # ── Compute actual weights from cash + holdings ───────────────────

    def _compute_weights(self, prices: np.ndarray) -> None:
        """Recompute ``_current_weights`` from explicit cash and holdings."""
        stock_values = self.holdings * prices
        self._portfolio_value = float(self._cash_balance + stock_values.sum())
        self.total_asset = self._portfolio_value

        if self._portfolio_value > EPS:
            inv_val = 1.0 / self._portfolio_value
            self._current_weights[0] = self._cash_balance * inv_val
            self._current_weights[1:] = stock_values * inv_val
        else:
            self._current_weights[0] = 1.0
            self._current_weights[1:] = 0.0

    # ── Reset ─────────────────────────────────────────────────────────

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        self.time = 0

        if self.initial_portfolio_state is not None:
            # Continued-from-training: restore cash and holdings
            ps = self.initial_portfolio_state
            self._cash_balance = float(ps["cash"])
            self.holdings = np.array(ps["holdings"], dtype=np.float64, copy=True)

            # Derive portfolio value from actual state at day-0 prices
            day0_prices = self._prices_f64[self.time]
            stock_values = self.holdings * day0_prices
            self._portfolio_value = float(self._cash_balance + stock_values.sum())
        else:
            # Fresh start: 100% cash
            self._cash_balance = float(self._initial_amount)
            self._portfolio_value = float(self._initial_amount)
            self.holdings = np.zeros(self.stock_dim, dtype=np.float64)

        self.total_asset = self._portfolio_value
        self.cash = self._cash_balance

        self._current_weights = np.zeros(1 + self.stock_dim, dtype=np.float32)
        if self.initial_portfolio_state is not None:
            self._compute_weights(self._prices_f64[self.time])
        else:
            self._current_weights[0] = 1.0  # 100% cash

        self._actions_memory = [self._current_weights.copy()]
        self._final_weights = [self._current_weights.copy()]
        self._asset_memory = {
            "initial": [self._portfolio_value],
            "final": [self._portfolio_value],
        }
        self._portfolio_return_memory = [0.0]
        self._date_memory = [self.date_list[self.time]]

        self.episode_return = 0.0

        if options is None or options.get("reset_impact_model", True):
            self.impact_model.reset()

        self._bind_impact_model()

        return self._build_state(), {}

    # ── Cash-constrained buy sizing ───────────────────────────────────

    def _fit_buys_to_cash(
        self,
        buy_shares: np.ndarray,
        buy_prices: np.ndarray,
        buy_vols: np.ndarray,
        buy_volumes: np.ndarray,
        buy_sym_idx: np.ndarray,
        avail_cash: float,
        full_outlay: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Scale integer buy shares uniformly so notional + impact <= avail_cash.

        Uses permutation-invariant scalar bisection over ``scale in [0.0, 1.0]``
        so the resulting buy allocation is independent of stock ordering. Because
        superlinear impact makes ``s_guess = avail_cash / full_outlay`` a lower
        bound on the affordable scale, ``floor(buy_shares * s_guess) == 0`` does
        not abort the search, while 1-ULP rounding that pushes ``c_outlay`` above
        ``avail_cash`` at ``s_guess`` cleanly bisects ``[0.0, s_guess]``.
        """
        if avail_cash <= 0.0 or full_outlay <= 0.0:
            return np.zeros_like(buy_shares), np.zeros(
                buy_shares.shape[0], dtype=np.float64
            )

        s_guess = min(1.0, avail_cash / full_outlay)
        lo = s_guess
        hi = 1.0
        best_shares = np.zeros_like(buy_shares)
        lo_cand = best_shares
        hi_cand = buy_shares

        cand = np.floor(buy_shares * s_guess).astype(np.int64)
        if cand.any():
            c_costs, _ = self.impact_model.preview_trades_batch(
                cand.astype(np.float64),
                buy_prices,
                buy_vols,
                buy_volumes,
                symbol_indices=buy_sym_idx,
            )
            c_outlay = float(np.dot(cand, buy_prices) + c_costs.sum())
            if c_outlay <= avail_cash:
                best_shares = cand
                lo_cand = cand
                if np.array_equal(cand, buy_shares):
                    hi = lo
            else:
                lo = 0.0
                hi = s_guess
                hi_cand = cand

        for _ in range(20):
            if hi - lo <= 1e-9 or np.array_equal(lo_cand, hi_cand):
                break
            mid = 0.5 * (lo + hi)
            mid_cand = np.floor(buy_shares * mid).astype(np.int64)
            if np.array_equal(mid_cand, hi_cand):
                hi = mid
                continue
            if np.array_equal(mid_cand, lo_cand):
                lo = mid
                continue
            if not mid_cand.any():
                # All-zero buy shares cost $0 <= avail_cash, so mid is too small
                lo = mid
                lo_cand = mid_cand
                continue
            m_costs, _ = self.impact_model.preview_trades_batch(
                mid_cand.astype(np.float64),
                buy_prices,
                buy_vols,
                buy_volumes,
                symbol_indices=buy_sym_idx,
            )
            m_outlay = float(np.dot(mid_cand, buy_prices) + m_costs.sum())
            if m_outlay <= avail_cash:
                lo = mid
                lo_cand = mid_cand
                best_shares = mid_cand
            else:
                hi = mid
                hi_cand = mid_cand

        if not best_shares.any():
            # Guard against float rounding when s_guess is 1 ULP below 1.0
            committed, final_costs, _ = self.impact_model.try_apply_trades_batch(
                buy_shares.astype(np.float64),
                buy_prices,
                buy_vols,
                buy_volumes,
                buy_sym_idx,
                avail_cash,
            )
            if committed:
                return buy_shares.copy(), final_costs
            return np.zeros_like(buy_shares), np.zeros(
                buy_shares.shape[0], dtype=np.float64
            )

        committed, final_costs, _ = self.impact_model.try_apply_trades_batch(
            best_shares.astype(np.float64),
            buy_prices,
            buy_vols,
            buy_volumes,
            buy_sym_idx,
            avail_cash,
        )
        if not committed:
            return np.zeros_like(buy_shares), np.zeros(
                buy_shares.shape[0], dtype=np.float64
            )
        return best_shares, final_costs

    def _apply_custom_buy_with_budget(
        self,
        sym: str,
        shares: int,
        price: float,
        volatility: float,
        volume: float,
        avail_cash: float,
    ) -> Tuple[int, float]:
        """Execute a custom-model buy within ``avail_cash`` without leaking impact on rejection."""
        if shares <= 0 or price <= 0.0 or avail_cash <= 0.0:
            return 0, 0.0

        max_notional_shares = int(avail_cash // price)
        if max_notional_shares <= 0:
            return 0, 0.0
        cur_shares = min(shares, max_notional_shares)

        perm_state = getattr(self.impact_model, "_perm_state", None)
        transient_states = getattr(self.impact_model, "_transient_states", None)

        def _try_once(qty: int) -> Tuple[bool, float]:
            has_perm = perm_state is not None
            was_active = sym in perm_state if has_perm else False
            prev_val = perm_state.get(sym, 0.0) if (has_perm and was_active) else None
            has_transient = transient_states is not None
            was_t_active = sym in transient_states if has_transient else False
            prev_t_val = (
                transient_states.get(sym, 0.0)
                if (has_transient and was_t_active)
                else None
            )
            res = self.impact_model.apply_trade(qty, price, volatility, volume, sym)
            outlay = qty * price + res.cost
            if outlay <= avail_cash:
                return True, res.cost
            # Roll back permanent and transient impact for rejected buy attempt
            if has_perm:
                if was_active:
                    perm_state[sym] = prev_val
                else:
                    perm_state.pop(sym, None)
            if has_transient:
                if was_t_active:
                    transient_states[sym] = prev_t_val
                else:
                    transient_states.pop(sym, None)
            return False, outlay

        ok, outlay_or_cost = _try_once(cur_shares)
        if ok:
            return cur_shares, outlay_or_cost

        # One linear downsize attempt using the realized cost ratio
        if outlay_or_cost > 0.0:
            scaled = int(np.floor(cur_shares * (avail_cash / outlay_or_cost)))
            if 0 < scaled < cur_shares:
                ok2, cost2 = _try_once(scaled)
                if ok2:
                    return scaled, cost2

        return 0, 0.0

    # ── Step ──────────────────────────────────────────────────────────

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        self.time += 1
        terminated = self.time >= self.max_step

        safe_prices = self._prices_f64[self.time]
        safe_volatility = self._vol_f64[self.time]
        safe_volume = self._volume_f64[self.time]
        all_pos_prices = self._all_pos_prices
        all_pos_volume = self._all_pos_volume

        # ── 1. Mark-to-market at new prices (before rebalancing) ──────
        stock_values_pre = self.holdings * safe_prices
        value_pre = float(self._cash_balance + stock_values_pre.sum())
        self._asset_memory["initial"].append(value_pre)

        # ── 2. Target weights from softmax ────────────────────────────
        weights = self._softmax_normalization(actions)
        self._actions_memory.append(weights.astype(np.float32))

        # ── 3. Compute rebalancing trades (in shares) ─────────────────
        target_stock_values = value_pre * weights[1:]
        trades_in_value = target_stock_values - stock_values_pre

        if all_pos_prices:
            trades_in_shares = np.trunc(trades_in_value / safe_prices).astype(np.int64)
        else:
            raw_shares = np.zeros(self.stock_dim, dtype=np.float64)
            np.divide(
                trades_in_value, safe_prices, out=raw_shares, where=safe_prices > 0.0
            )
            trades_in_shares = raw_shares.astype(np.int64)

        # Volume constraint & no short selling (vectorized)
        max_vol_pct = max(float(self._max_trade_volume_pct), 0.0)
        if all_pos_volume:
            volume_limit = (safe_volume * max_vol_pct).astype(np.int64)
        else:
            volume_limit = np.floor(safe_volume * max_vol_pct).astype(np.int64)
        holdings_int = self.holdings.astype(np.int64)
        np.clip(trades_in_shares, -volume_limit, volume_limit, out=trades_in_shares)
        np.maximum(trades_in_shares, -holdings_int, out=trades_in_shares)
        if not all_pos_prices:
            trades_in_shares[safe_prices <= 0.0] = 0

        # ── 4. Execute sells first, then cash-constrained buys ────────
        total_impact_cost = 0.0
        total_traded_value = 0.0
        total_buy_value = 0.0
        total_sell_value = 0.0
        trades: List[Dict] = []

        sell_idx = np.flatnonzero(trades_in_shares < 0)
        buy_idx = np.flatnonzero(trades_in_shares > 0)
        has_trades = sell_idx.size > 0 or buy_idx.size > 0

        turnover_percentiles = (
            self._calculate_turnover_percentiles(safe_prices, safe_volume)
            if has_trades
            else None
        )

        if self._has_try_batch_impact:
            self._bind_impact_model()
            sym_indices = self._symbol_indices

            # Phase 1: execute all sells first to free cash
            if sell_idx.size > 0:
                sell_shares = trades_in_shares[sell_idx]
                s_prices = safe_prices[sell_idx]
                s_vols = safe_volatility[sell_idx]
                s_volumes = safe_volume[sell_idx]
                s_sym_idx = sym_indices[sell_idx]

                sell_costs, _ = self.impact_model.apply_trades_batch(
                    sell_shares.astype(np.float64),
                    s_prices,
                    s_vols,
                    s_volumes,
                    symbol_indices=s_sym_idx,
                )
                abs_sell = -sell_shares
                s_notionals = abs_sell * s_prices
                s_notional_sum = float(s_notionals.sum())
                s_cost_sum = float(sell_costs.sum())

                self._cash_balance += s_notional_sum - s_cost_sum
                self.holdings[sell_idx] = np.maximum(
                    self.holdings[sell_idx] + sell_shares, 0.0
                )

                total_sell_value += s_notional_sum
                total_traded_value += s_notional_sum
                total_impact_cost += s_cost_sum

                if all_pos_volume:
                    s_povs = abs_sell / s_volumes
                else:
                    s_povs = np.divide(
                        abs_sell,
                        s_volumes,
                        out=np.zeros(sell_idx.size, dtype=np.float64),
                        where=s_volumes > 0.0,
                    )
                trades.extend(
                    {
                        "stock_idx": idx_v,
                        "side": "sell",
                        "shares": sh_v,
                        "notional": not_v,
                        "pov": pov_v,
                        "turnover_percentile": tp_v,
                    }
                    for idx_v, sh_v, not_v, pov_v, tp_v in zip(
                        sell_idx.tolist(),
                        abs_sell.tolist(),
                        s_notionals.tolist(),
                        s_povs.tolist(),
                        turnover_percentiles[sell_idx].tolist(),
                    )
                )

            # Phase 2: execute cash-constrained buys
            if buy_idx.size > 0 and self._cash_balance > 0.0:
                buy_shares = trades_in_shares[buy_idx]
                b_prices = safe_prices[buy_idx]
                b_vols = safe_volatility[buy_idx]
                b_volumes = safe_volume[buy_idx]
                b_sym_idx = sym_indices[buy_idx]

                buy_notional = float(np.dot(buy_shares, b_prices))
                if buy_notional <= self._cash_balance:
                    committed, buy_costs, _ = self.impact_model.try_apply_trades_batch(
                        buy_shares.astype(np.float64),
                        b_prices,
                        b_vols,
                        b_volumes,
                        b_sym_idx,
                        self._cash_balance,
                    )
                    if committed:
                        exec_buy_shares = buy_shares
                    else:
                        full_outlay = buy_notional + float(buy_costs.sum())
                        exec_buy_shares, buy_costs = self._fit_buys_to_cash(
                            buy_shares,
                            b_prices,
                            b_vols,
                            b_volumes,
                            b_sym_idx,
                            self._cash_balance,
                            full_outlay,
                        )
                else:
                    full_outlay = buy_notional + float(
                        self.impact_model.preview_trades_batch(
                            buy_shares.astype(np.float64),
                            b_prices,
                            b_vols,
                            b_volumes,
                            symbol_indices=b_sym_idx,
                        )[0].sum()
                    )
                    exec_buy_shares, buy_costs = self._fit_buys_to_cash(
                        buy_shares,
                        b_prices,
                        b_vols,
                        b_volumes,
                        b_sym_idx,
                        self._cash_balance,
                        full_outlay,
                    )

                exec_mask = exec_buy_shares > 0
                if exec_mask.any():
                    e_idx = buy_idx[exec_mask]
                    e_shares = exec_buy_shares[exec_mask]
                    e_prices = b_prices[exec_mask]
                    e_volumes = b_volumes[exec_mask]
                    e_costs = buy_costs[exec_mask]
                    e_notionals = e_shares * e_prices

                    e_notional_sum = float(e_notionals.sum())
                    e_cost_sum = float(e_costs.sum())
                    self._cash_balance = max(
                        0.0, self._cash_balance - (e_notional_sum + e_cost_sum)
                    )
                    self.holdings[e_idx] += e_shares

                    total_buy_value += e_notional_sum
                    total_traded_value += e_notional_sum
                    total_impact_cost += e_cost_sum

                    if all_pos_volume:
                        e_povs = e_shares / e_volumes
                    else:
                        e_povs = np.divide(
                            e_shares,
                            e_volumes,
                            out=np.zeros(e_idx.size, dtype=np.float64),
                            where=e_volumes > 0.0,
                        )
                    trades.extend(
                        {
                            "stock_idx": idx_v,
                            "side": "buy",
                            "shares": sh_v,
                            "notional": not_v,
                            "pov": pov_v,
                            "turnover_percentile": tp_v,
                        }
                        for idx_v, sh_v, not_v, pov_v, tp_v in zip(
                            e_idx.tolist(),
                            e_shares.tolist(),
                            e_notionals.tolist(),
                            e_povs.tolist(),
                            turnover_percentiles[e_idx].tolist(),
                        )
                    )
        else:
            # Fallback path for custom ImpactModel subclasses without vectorized hooks
            for i_np in sell_idx:
                i = int(i_np)
                ts = int(trades_in_shares[i])
                res = self.impact_model.apply_trade(
                    ts,
                    float(safe_prices[i]),
                    float(safe_volatility[i]),
                    float(safe_volume[i]),
                    self.stock_symbols[i],
                )
                notional = abs(ts) * float(safe_prices[i])
                pov = abs(ts) / float(safe_volume[i]) if safe_volume[i] > 0.0 else 0.0
                self._cash_balance += notional - res.cost
                self.holdings[i] = max(self.holdings[i] + ts, 0.0)
                total_sell_value += notional
                total_traded_value += notional
                total_impact_cost += res.cost
                trades.append(
                    {
                        "stock_idx": i,
                        "side": "sell",
                        "shares": abs(ts),
                        "notional": notional,
                        "pov": pov,
                        "turnover_percentile": float(turnover_percentiles[i]),
                    }
                )

            if buy_idx.size > 0 and self._cash_balance > 0.0:
                b_prices = safe_prices[buy_idx]
                buy_notional_sum = float(np.dot(trades_in_shares[buy_idx], b_prices))
                scale = (
                    min(1.0, self._cash_balance / buy_notional_sum)
                    if buy_notional_sum > self._cash_balance and buy_notional_sum > 0.0
                    else 1.0
                )

                for i_np in buy_idx:
                    i = int(i_np)
                    if self._cash_balance <= 0.0:
                        break
                    p_i = float(safe_prices[i])
                    ts, cost_i = self._apply_custom_buy_with_budget(
                        self.stock_symbols[i],
                        int(np.floor(trades_in_shares[i] * scale)),
                        p_i,
                        float(safe_volatility[i]),
                        float(safe_volume[i]),
                        self._cash_balance,
                    )
                    if ts <= 0:
                        continue
                    notional = ts * p_i
                    pov = ts / float(safe_volume[i]) if safe_volume[i] > 0.0 else 0.0
                    self._cash_balance = max(
                        0.0, self._cash_balance - (notional + cost_i)
                    )
                    self.holdings[i] += ts
                    total_buy_value += notional
                    total_traded_value += notional
                    total_impact_cost += cost_i
                    trades.append(
                        {
                            "stock_idx": i,
                            "side": "buy",
                            "shares": ts,
                            "notional": notional,
                            "pov": pov,
                            "turnover_percentile": float(turnover_percentiles[i]),
                        }
                    )

        # ── 5. Decay permanent impact ─────────────────────────────────
        self.impact_model.end_day(self.date_list[self.time])

        # ── 6. Post-trade portfolio value and actual weights ──────────
        self._compute_weights(safe_prices)
        self.cash = self._cash_balance

        self._final_weights.append(self._current_weights.copy())
        self._asset_memory["final"].append(self._portfolio_value)

        # ── 7. Reward: log return (original paper) ────────────────────
        last_value = self._asset_memory["final"][-2]
        rate_of_return = self._portfolio_value / last_value if last_value > EPS else 1.0
        portfolio_return = rate_of_return - 1
        log_return = np.log(max(rate_of_return, EPS))

        self._portfolio_return_memory.append(portfolio_return)
        self._date_memory.append(self.date_list[self.time])
        reward = float(log_return * self._reward_scaling)

        if terminated:
            self.episode_return = (
                self.total_asset / self._initial_amount
                if self._initial_amount > 0
                else 0.0
            )

        turnover = total_traded_value / self.total_asset if self.total_asset > 0 else 0
        info = {
            "turnover": turnover,
            "cost": total_impact_cost,
            "total_buy_value": total_buy_value,
            "total_sell_value": total_sell_value,
            "cash": self.cash,
            "trades": trades,
        }

        return self._build_state(), reward, terminated, False, info

    # ── State construction ────────────────────────────────────────────

    def _build_state(self) -> np.ndarray:
        """Build the flat observation vector.

        Components (original POE spirit, adapted for config-dict input):
        * price_variation(N): ratio curr_price / prev_price  (1.0 at t=0)
        * current_weights(1+N): actual cash weight + stock weights
        * last_action(1+N): the previous softmax weights (target)
        * permanent_impact(N): cumulative impact from the model
        * tech(T): technical indicators
        """
        n = self.stock_dim
        out = np.empty(self.state_dim, dtype=np.float32)

        if self.time == 0:
            out[:n] = 1.0
        elif self._all_pos_prices:
            out[:n] = self._prices_f64[self.time] / self._prices_f64[self.time - 1]
        else:
            prev = self._prices_f64[self.time - 1]
            curr = self._prices_f64[self.time]
            pv = np.ones(n, dtype=np.float64)
            np.divide(curr, prev, out=pv, where=prev > 0.0)
            out[:n] = pv

        out[n : self._s_last_action] = self._current_weights
        out[self._s_last_action : self._s_perm] = self._actions_memory[-1]
        out[self._s_perm : self._s_tech] = self._get_perm_impact()
        out[self._s_tech :] = self.tech_array[min(self.time, self.max_step)]
        return out

    def render(self, mode="human"):
        return self.total_asset
