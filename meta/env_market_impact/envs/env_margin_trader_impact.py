"""
Margin Trading Environment with Market Impact

This environment adapts the "Margin Trader" paper by Gu et al. (2023) to the
FinRL-Meta framework, incorporating a realistic market impact model while
preserving the original reward function and state representation from the paper.

Original reward (Section 4.2.3):
    R_t = lambda_1 * profit_t + lambda_2 * risk_t
    profit_t = e_{t+1} - e_t   (equity change)
    risk_t   = annualized rolling Sharpe ratio over the last ``sharpe_window`` steps

Original state (Section 4.2.1):
    S_t = [b^l_t, l^l_t, e^l_t, l^s_t, b^s_t, e^s_t, p_t, n_t, t_t]

    b^l = available cash balance in long position
    l^l = loan (cash borrowed from broker)
    e^l = long equity = b^l + long_market_value - l^l
    l^s = available limit in short position (remaining shortable market value)
    b^s = credit balance (initial borrowing limit + initial deposit)
    e^s = short equity = b^s - l^s - short_market_value

    We append permanent_impact and cooldown arrays from the impact model.

The action space is ``stock_dim`` (one action per stock).  Positive actions
buy (or cover short then buy long); negative actions sell (or sell long then
open short).  This automatic position-flipping replaces the paper's dual-action
(2N) + Position Fusion Module design while being functionally equivalent.

The impact model integration (permanent impact tracking, ``end_day()`` decay,
trade-level logging) and the runner interface (normalizer stubs, ``total_asset``,
``cash``, etc.) are added on top of the original formulation.

Reference:
    Gu, J., Du, W., Rahman, A. M. M., & Wang, G. (2023).
    Margin Trader: A Reinforcement Learning Framework for Portfolio
    Management with Margin and Constraints.
    In Proceedings of the Fourth ACM International Conference on AI in
    Finance (pp. 610-618).
"""

from __future__ import annotations

from collections import deque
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


class MarginTraderImpactEnv(gym.Env):
    """
    A margin trading environment that incorporates a market impact model.

    Preserves the Gu et al. (2023) six-variable margin accounting
    (``cash, loan, long_equity, limit, credit, short_equity``), reward
    function (``lambda_1 * profit + lambda_2 * annualized_rolling_sharpe``),
    Margin Adjustment Module, and Maintenance Detection Module, while adding
    pluggable impact models, trade-level logging, and runner-compatible
    interface attributes.
    """

    metadata = {"render.modes": ["human"]}

    def __init__(
        self,
        config: Dict,
        initial_capital: float = 1e9,
        max_stock_pct: float = 0.02,
        initial_stocks: Optional[np.ndarray] = None,
        # ── Paper margin parameters (Section 4.1) ─────────────────
        margin_rate: float = 2.0,
        long_short_ratio: float = 1.0,
        maintenance_margin: float = 0.3,
        maintenance_warning: float = 0.4,
        # ── Trade constraints ──────────────────────────────────────
        max_trade_volume_pct: float = 0.1,
        impact_model: Optional[ImpactModel] = None,
        # ── Paper reward parameters (Section 4.2.3 & 5.4) ─────────
        lambda_1: float = 1e-5,
        lambda_2: float = 0.01,
        sharpe_window: int = 5,
        # ── Margin adjustment period (Section 4.3.2) ──────────────
        margin_adjust_period: int = 30,
        # ── State transfer (continued-from-training OOS runs) ─────
        initial_margin_state: Optional[Dict] = None,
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
        self.max_stock_pct = max_stock_pct
        self.initial_capital = initial_capital
        self.initial_stocks = (
            np.zeros(self.stock_dim, dtype=np.float64)
            if initial_stocks is None
            else np.array(initial_stocks, dtype=np.float64, copy=True)
        )

        self.margin_rate = margin_rate
        self.long_short_ratio = long_short_ratio
        self.maintenance_margin = maintenance_margin
        self.maintenance_warning = maintenance_warning
        self.max_trade_volume_pct = max_trade_volume_pct
        self.margin_adjust_period = margin_adjust_period
        self.impact_model = (
            impact_model if impact_model is not None else SqrtImpactModel()
        )

        self.initial_margin_state = initial_margin_state
        self.lambda_1 = lambda_1
        self.lambda_2 = lambda_2
        self.sharpe_window = sharpe_window

        self._symbol_indices: Optional[np.ndarray] = None
        self._bound_reset_gen: int = -1
        self._can_preview_batch: bool = False
        self._is_exact_builtin_impact: bool = False

        # State: [cash, loan, long_equity, limit, credit, short_equity,
        #         prices(N), holdings(N), perm_impact(N), cooldown(N), tech(T)]
        self._tech_dim = self.tech_array.shape[1]
        self.state_dim = 6 + (4 * self.stock_dim) + self._tech_dim
        self.action_dim = self.stock_dim
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.state_dim,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1, high=1, shape=(self.action_dim,), dtype=np.float32
        )
        self.max_step = max(self.price_array.shape[0] - 1, 0)

        self._refresh_impact_flags()
        self._bind_impact_model()

    def _has_vectorized_batch_preview(self, model: ImpactModel) -> bool:
        mtype = type(model)
        base_preview = getattr(ImpactModel, "preview_trades_batch", None)
        cls_preview = getattr(mtype, "preview_trades_batch", None)
        if not (
            bool(getattr(model, "_supports_vectorized_batch", False))
            and cls_preview is not None
            and cls_preview is not base_preview
        ):
            return False
        for builtin_cls in (
            SqrtImpactModel,
            ACImpactModel,
            OWImpactModel,
            BaselineImpactModel,
        ):
            if isinstance(model, builtin_cls) and mtype is not builtin_cls:
                if (
                    mtype.apply_trade is not builtin_cls.apply_trade
                    and cls_preview
                    is getattr(builtin_cls, "preview_trades_batch", None)
                ):
                    return False
                break
        return True

    def _has_vectorized_batch_apply(self, model: ImpactModel) -> bool:
        mtype = type(model)
        base_apply = getattr(ImpactModel, "apply_trades_batch", None)
        cls_apply = getattr(mtype, "apply_trades_batch", None)
        if cls_apply is None or cls_apply is base_apply:
            return False
        for builtin_cls in (
            SqrtImpactModel,
            ACImpactModel,
            OWImpactModel,
            BaselineImpactModel,
        ):
            if isinstance(model, builtin_cls) and mtype is not builtin_cls:
                if (
                    mtype.apply_trade is not builtin_cls.apply_trade
                    and cls_apply is getattr(builtin_cls, "apply_trades_batch", None)
                ):
                    return False
                break
        return True

    def _refresh_impact_flags(self) -> None:
        mtype = type(self.impact_model)
        self._is_exact_builtin_impact = mtype in (
            SqrtImpactModel,
            ACImpactModel,
            OWImpactModel,
            BaselineImpactModel,
        )
        self._can_preview_batch = (
            self._is_exact_builtin_impact
            or self._has_vectorized_batch_preview(self.impact_model)
        )

    def _bind_impact_model(self) -> None:
        if hasattr(self.impact_model, "register_symbols"):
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

    # ── Vectorized impact evaluation helper ───────────────────────────

    def _batch_impact_eval_with_state(
        self,
        indices: np.ndarray,
        signed_shares: np.ndarray,
        prices: np.ndarray,
        volatilities: np.ndarray,
        volumes: np.ndarray,
        commit: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """Evaluate impact costs, permanent shifts, optional OW transient state, and validity mask.

        All returned arrays have full length ``len(indices)`` (with ``valid_mask``
        set to ``None`` when every entry is active) so callers can safely filter
        by any execution mask without length mismatch or symbol misalignment.
        """
        n = indices.size
        if n == 0:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty.copy(), None, None

        model = self.impact_model
        mtype = type(model)
        if mtype is SqrtImpactModel:
            if volumes.min() > 0.0 and np.all(signed_shares != 0.0):
                abs_s = np.abs(signed_shares)
                peak = (model.Y * volatilities) * np.sqrt(abs_s / volumes)
                shifts = np.sign(signed_shares) * (model.perm_fraction * peak) * prices
                costs = (model._k * abs_s * prices) * peak
                if commit:
                    perm_state = model._perm_state
                    syms = self.stock_symbols
                    for idx_v, sh_v in zip(indices.tolist(), shifts.tolist()):
                        sym = syms[idx_v]
                        perm_state[sym] += sh_v
                return costs, shifts, None, None
            costs = np.zeros(n, dtype=np.float64)
            shifts = np.zeros(n, dtype=np.float64)
            valid = (volumes > 0.0) & (signed_shares != 0.0)
            if not valid.any():
                return costs, shifts, None, valid
            abs_s = np.abs(signed_shares[valid])
            p_v = prices[valid]
            peak = (model.Y * volatilities[valid]) * np.sqrt(abs_s / volumes[valid])
            s_v = np.sign(signed_shares[valid]) * (model.perm_fraction * peak) * p_v
            costs[valid] = (model._k * abs_s * p_v) * peak
            shifts[valid] = s_v
            if commit:
                perm_state = model._perm_state
                syms = self.stock_symbols
                for idx_v, sh_v in zip(indices[valid].tolist(), s_v.tolist()):
                    sym = syms[idx_v]
                    perm_state[sym] += sh_v
            return costs, shifts, None, valid

        if mtype is ACImpactModel:
            if volumes.min() > 0.0 and np.all(signed_shares != 0.0):
                abs_s = np.abs(signed_shares)
                part = abs_s / volumes
                notional = abs_s * prices
                shifts = (
                    (model.alpha * volatilities) * (signed_shares / volumes) * prices
                )
                costs = (
                    0.5 * np.abs(shifts) * abs_s
                    + model.epsilon * notional
                    + (model.beta * volatilities) * part * notional
                )
                if commit:
                    perm_state = model._perm_state
                    syms = self.stock_symbols
                    for idx_v, sh_v in zip(indices.tolist(), shifts.tolist()):
                        sym = syms[idx_v]
                        perm_state[sym] += sh_v
                return costs, shifts, None, None
            costs = np.zeros(n, dtype=np.float64)
            shifts = np.zeros(n, dtype=np.float64)
            valid = (volumes > 0.0) & (signed_shares != 0.0)
            if not valid.any():
                return costs, shifts, None, valid
            ts_v = signed_shares[valid]
            abs_s = np.abs(ts_v)
            p_v = prices[valid]
            sig_v = volatilities[valid]
            v_v = volumes[valid]
            part = abs_s / v_v
            notional = abs_s * p_v
            s_v = (model.alpha * sig_v) * (ts_v / v_v) * p_v
            shifts[valid] = s_v
            costs[valid] = (
                0.5 * np.abs(s_v) * abs_s
                + model.epsilon * notional
                + (model.beta * sig_v) * part * notional
            )
            if commit:
                perm_state = model._perm_state
                syms = self.stock_symbols
                for idx_v, sh_v in zip(indices[valid].tolist(), s_v.tolist()):
                    sym = syms[idx_v]
                    perm_state[sym] += sh_v
            return costs, shifts, None, valid

        if mtype is OWImpactModel:
            costs = np.zeros(n, dtype=np.float64)
            shifts = np.zeros(n, dtype=np.float64)
            all_valid = bool(volumes.min() > 0.0 and np.all(signed_shares != 0.0))
            valid = None if all_valid else ((volumes > 0.0) & (signed_shares != 0.0))
            if not all_valid and not valid.any():
                return costs, shifts, np.zeros(n, dtype=np.float64), valid
            ts_v = signed_shares if all_valid else signed_shares[valid]
            p_v = prices if all_valid else prices[valid]
            sig_v = volatilities if all_valid else volatilities[valid]
            v_v = volumes if all_valid else volumes[valid]
            v_idx = indices if all_valid else indices[valid]

            abs_s = np.abs(ts_v)
            inst = (model.Y * sig_v) * np.sqrt(abs_s / v_v)
            s_v = np.sign(ts_v) * (model.perm_fraction * inst) * p_v
            notional = abs_s * p_v
            decay = float(np.exp(-model.kappa))
            t_state = model._transient_states
            syms = self.stock_symbols
            prev_tr = np.fromiter(
                (t_state.get(syms[i], 0.0) for i in v_idx.tolist()),
                dtype=np.float64,
                count=v_idx.size,
            )
            decayed_tr = prev_tr * decay
            c_v = (
                0.5 * np.abs(s_v) * abs_s
                + ((1.0 - model.perm_fraction) * inst) * notional
                + decayed_tr * notional
            )
            tr_v = decayed_tr + inst
            if all_valid:
                shifts = s_v
                costs = c_v
                new_tr = tr_v
            else:
                shifts[valid] = s_v
                costs[valid] = c_v
                new_tr = np.zeros(n, dtype=np.float64)
                new_tr[valid] = tr_v
            if commit:
                perm_state = model._perm_state
                for idx_v, sh_v, new_tr_v in zip(
                    v_idx.tolist(), s_v.tolist(), tr_v.tolist()
                ):
                    sym = syms[idx_v]
                    t_state[sym] = new_tr_v
                    perm_state[sym] += sh_v
                return costs, shifts, None, valid
            return costs, shifts, new_tr, valid

        if mtype is BaselineImpactModel:
            costs = (model.fee_rate * np.abs(signed_shares)) * prices
            return costs, np.zeros(n, dtype=np.float64), None, None

        costs, shifts = self._batch_impact_eval(
            indices, signed_shares, prices, volatilities, volumes, commit=commit
        )
        return costs, shifts, None, None

    def _commit_batch_shifts(
        self,
        indices: np.ndarray,
        shifts: np.ndarray,
        ow_new_transient: Optional[np.ndarray] = None,
        valid_mask: Optional[np.ndarray] = None,
    ) -> None:
        if indices.size == 0:
            return
        if valid_mask is not None:
            if not valid_mask.any():
                return
            indices = indices[valid_mask]
            shifts = shifts[valid_mask]
            if ow_new_transient is not None:
                ow_new_transient = ow_new_transient[valid_mask]

        model = self.impact_model
        mtype = type(model)
        if mtype is BaselineImpactModel:
            return
        if ow_new_transient is not None and mtype is OWImpactModel:
            t_state = model._transient_states
            perm_state = model._perm_state
            syms = self.stock_symbols
            for idx_v, sh_v, tr_v in zip(
                indices.tolist(), shifts.tolist(), ow_new_transient.tolist()
            ):
                sym = syms[idx_v]
                t_state[sym] = tr_v
                perm_state[sym] += sh_v
            return
        perm_state = model._perm_state
        syms = self.stock_symbols
        for idx_v, sh_v in zip(indices.tolist(), shifts.tolist()):
            sym = syms[idx_v]
            perm_state[sym] += sh_v

    def _batch_impact_eval(
        self,
        indices: np.ndarray,
        signed_shares: np.ndarray,
        prices: np.ndarray,
        volatilities: np.ndarray,
        volumes: np.ndarray,
        commit: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate (and optionally commit) impact costs and permanent shifts in batch.

        Delegates to ``impact_model.apply_trades_batch`` / ``preview_trades_batch``
        when available; otherwise vectorizes exact built-in model formulas (matching
        ``SqrtImpactModel``, ``ACImpactModel``, ``OWImpactModel``, and
        ``BaselineImpactModel`` by exact type) or falls back to ``apply_trade`` for
        custom subclasses.
        """
        n = indices.size
        if n == 0:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty.copy()

        model = self.impact_model
        if commit and self._has_vectorized_batch_apply(model):
            self._bind_impact_model()
            return model.apply_trades_batch(
                signed_shares,
                prices,
                volatilities,
                volumes,
                symbol_indices=(
                    self._symbol_indices[indices]
                    if self._symbol_indices is not None
                    else None
                ),
                symbols=(
                    [self.stock_symbols[int(i)] for i in indices]
                    if self._symbol_indices is None
                    else None
                ),
            )
        if not commit and self._has_vectorized_batch_preview(model):
            self._bind_impact_model()
            return model.preview_trades_batch(
                signed_shares,
                prices,
                volatilities,
                volumes,
                symbol_indices=(
                    self._symbol_indices[indices]
                    if self._symbol_indices is not None
                    else None
                ),
                symbols=(
                    [self.stock_symbols[int(i)] for i in indices]
                    if self._symbol_indices is None
                    else None
                ),
            )

        mtype = type(model)
        if mtype in (SqrtImpactModel, ACImpactModel, OWImpactModel):
            costs, shifts, _, _ = self._batch_impact_eval_with_state(
                indices, signed_shares, prices, volatilities, volumes, commit=commit
            )
            return costs, shifts

        if mtype is BaselineImpactModel:
            costs = (model.fee_rate * np.abs(signed_shares)) * prices
            return costs, np.zeros(n, dtype=np.float64)

        # Generic custom ImpactModel fallback
        costs = np.empty(n, dtype=np.float64)
        shifts = np.empty(n, dtype=np.float64)
        syms = self.stock_symbols
        for k in range(n):
            i = int(indices[k])
            res = model.apply_trade(
                float(signed_shares[k]),
                float(prices[k]),
                float(volatilities[k]),
                float(volumes[k]),
                syms[i],
            )
            costs[k] = res.cost
            shifts[k] = res.price_shift
        return costs, shifts

    # ── Permanent impact helpers ──────────────────────────────────────

    def _get_perm_impact(self) -> np.ndarray:
        return self.impact_model.get_perm_state_array(self.stock_symbols)

    # ── Normalizer stubs (runner compatibility) ───────────────────────

    def get_normalizer_state(self) -> Optional[Dict]:
        return None

    def set_normalizer_state(self, state: Dict, freeze: bool = True) -> None:
        pass

    # ── Margin state transfer (train → OOS continuation) ───────────────

    def get_margin_state(self) -> Dict:
        """Return current margin accounting state for env-to-env transfer.

        Pass the returned dict as ``initial_margin_state`` when constructing
        the OOS environment so that the test run continues from the exact
        end-of-training portfolio composition.
        """
        return {
            "long_cash": self.long_cash,
            "loan": self.loan,
            "long_equity": self.long_equity,
            "short_limit": self.short_limit,
            "short_credit": self.short_credit,
            "short_equity": self.short_equity,
            "stocks": self.stocks.copy(),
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

    # ── Rolling Sharpe (paper Section 4.2.3) ──────────────────────────

    def _rolling_sharpe(self) -> float:
        """Annualized Sharpe ratio over the last ``sharpe_window`` equity
        snapshots, matching the paper's formulation with sqrt(252) scaling."""
        n = len(self._equity_history)
        if n < 2:
            return 0.0
        equities = np.fromiter(self._equity_history, dtype=np.float64, count=n)
        returns = np.diff(equities) / (equities[:-1] + EPS)
        std = returns.std()
        if std < EPS:
            return 0.0
        return float((252.0**0.5) * returns.mean() / std)

    # ── Maintenance ratio checks (paper Section 4.3.3) ────────────────

    def _long_maintenance_from_adjusted(self, adjusted: np.ndarray) -> float:
        long_mv = float(np.dot(np.maximum(self.stocks, 0.0), adjusted))
        if long_mv <= 0.0:
            return 1.0
        return self.long_equity / long_mv

    def _short_maintenance_from_adjusted(self, adjusted: np.ndarray) -> float:
        short_mv = float(-np.dot(np.minimum(self.stocks, 0.0), adjusted))
        if short_mv <= 0.0:
            return 1.0
        return self.short_equity / short_mv

    def _check_long_maintenance(self, price: np.ndarray) -> float:
        """equity / long_market_value.  Returns 1.0 when no long holdings."""
        adjusted = price + self._get_perm_impact()
        return self._long_maintenance_from_adjusted(adjusted)

    def _check_short_maintenance(self, price: np.ndarray) -> float:
        """equity / short_market_value.  Returns 1.0 when no short holdings."""
        adjusted = price + self._get_perm_impact()
        return self._short_maintenance_from_adjusted(adjusted)

    # ── Reset ─────────────────────────────────────────────────────────

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        self.time = 0
        price = self._prices_f64[self.time]

        if self.initial_margin_state is not None:
            # Continued-from-training: restore full margin accounting state
            ms = self.initial_margin_state
            self.long_cash = float(ms["long_cash"])
            self.loan = float(ms["loan"])
            self.long_equity = float(ms["long_equity"])
            self.short_limit = float(ms["short_limit"])
            self.short_credit = float(ms["short_credit"])
            self.short_equity = float(ms["short_equity"])
            self.stocks = np.array(ms["stocks"], dtype=np.float64, copy=True)
        else:
            # Fresh start: derive margin accounting from initial_capital
            # (paper Section 4.1)
            r = self.long_short_ratio / (self.long_short_ratio + 1)
            equity_long = r * self.initial_capital
            equity_short = self.initial_capital - equity_long

            # Long account (paper: b^l = k*e_l, l^l = (k-1)*e_l, e^l = e_l)
            self.long_cash = float(equity_long * self.margin_rate)
            self.loan = float(equity_long * (self.margin_rate - 1))
            self.long_equity = float(equity_long)

            # Short account (paper: l^s = k*e_s, b^s = (k+1)*e_s, e^s = e_s)
            self.short_limit = float(equity_short * self.margin_rate)
            self.short_credit = float((self.margin_rate + 1) * equity_short)
            self.short_equity = float(equity_short)

            self.stocks = self.initial_stocks.copy()

        self.stocks_cool_down = np.zeros_like(self.stocks)

        if options is None or options.get("reset_impact_model", True):
            self.impact_model.reset()
        self._refresh_impact_flags()
        self._bind_impact_model()

        self.total_asset = self.long_equity + self.short_equity
        self.initial_total_asset = self.total_asset
        self.cash = max(self.long_cash - self.loan, 0.0)
        self.episode_return = 0.0

        self._equity_history: deque = deque(maxlen=self.sharpe_window + 1)
        self._equity_history.append(self.total_asset)

        return self.get_state(price), {}

    # ── Position sizing (mirrors MACEStockTradingEnv) ────────────────

    def _calculate_trade_shares(
        self,
        actions: np.ndarray,
        prices: np.ndarray,
        volume: np.ndarray,
        total_equity: float,
    ) -> np.ndarray:
        """Compute integer trade-share vector respecting position limits.

        ``max_stock_pct`` defines the **maximum position** (not trade) as a
        fraction of total equity.  This ensures equal notional exposure per
        stock regardless of price and produces trades large enough for
        observable market impact.
        """
        act = np.asarray(actions, dtype=np.float64)
        if not np.isfinite(act).all():
            act = np.where(np.isfinite(act), act, 0.0)

        max_position_value = max(float(total_equity) * self.max_stock_pct, 0.0)
        current = self.stocks.astype(np.int64)
        if self._all_pos_prices and np.all(prices > 0.0):
            max_shares = (max_position_value / prices).astype(np.int64)
            desired_trade = (act * max_shares).astype(np.int64)
            target_pos = np.clip(current + desired_trade, -max_shares, max_shares)
            trade_shares = target_pos - current
        else:
            valid_p = np.isfinite(prices) & (prices > 0.0)
            raw_max = np.zeros(self.stock_dim, dtype=np.float64)
            np.divide(max_position_value, prices, out=raw_max, where=valid_p)
            max_shares = raw_max.astype(np.int64)
            desired_trade = (act * max_shares).astype(np.int64)
            target_pos = np.clip(current + desired_trade, -max_shares, max_shares)
            trade_shares = target_pos - current
            trade_shares[~valid_p] = 0

        max_vol_pct = max(float(self.max_trade_volume_pct), 0.0)
        if self._all_pos_volume and np.all(volume > 0.0):
            volume_limit = (volume * max_vol_pct).astype(np.int64)
        else:
            valid_v = np.isfinite(volume) & (volume > 0.0)
            volume_limit = np.floor(
                np.where(valid_v, volume, 0.0) * max_vol_pct
            ).astype(np.int64)
        np.clip(trade_shares, -volume_limit, volume_limit, out=trade_shares)
        return trade_shares

    # ── Step ──────────────────────────────────────────────────────────

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        self.time += 1
        self.stocks_cool_down += 1
        done = self.time >= self.max_step

        trade_price = self._prices_f64[self.time - 1]
        volatility = self._vol_f64[self.time - 1]
        volume = self._volume_f64[self.time - 1]

        begin_total_asset = self.long_equity + self.short_equity

        trade_shares = self._calculate_trade_shares(
            actions, trade_price, volume, begin_total_asset
        )

        sell_idx = np.flatnonzero(trade_shares < 0)
        buy_idx = np.flatnonzero(trade_shares > 0)
        has_orders = sell_idx.size > 0 or buy_idx.size > 0

        if has_orders:
            tp_idx = min(self.time, self.max_step)
            turnover_percentiles = self._calculate_turnover_percentiles(
                self._prices_f64[tp_idx], self._volume_f64[tp_idx]
            )
        else:
            turnover_percentiles = None

        total_traded_value = 0.0
        total_trade_cost = 0.0
        total_buy_value = 0.0
        total_sell_value = 0.0
        trades: List[Dict] = []

        if has_orders:
            if self._can_preview_batch:
                total_buy_value, total_sell_value, total_trade_cost = (
                    self._execute_batch_trades(
                        trade_price,
                        volatility,
                        volume,
                        sell_idx,
                        buy_idx,
                        trade_shares,
                        turnover_percentiles,
                        trades,
                    )
                )
            else:
                order = np.argsort(trade_shares)
                for i_idx in order:
                    i = int(i_idx)
                    if trade_shares[i] == 0:
                        continue
                    traded_value, trade_cost, trade_sides = self._execute_trade(
                        i, int(trade_shares[i]), trade_price, volatility, volume
                    )
                    if traded_value > 0:
                        v_i = float(volume[i])
                        pov = abs(int(trade_shares[i])) / v_i if v_i > 0.0 else 0.0
                        p_i = float(trade_price[i])
                        tp_i = float(turnover_percentiles[i])
                        for side_info in trade_sides:
                            sh = side_info["shares"]
                            trades.append(
                                {
                                    "stock_idx": i,
                                    "side": side_info["side"],
                                    "shares": sh,
                                    "notional": sh * p_i,
                                    "pov": pov,
                                    "turnover_percentile": tp_i,
                                }
                            )
                        if trade_shares[i] > 0:
                            total_buy_value += traded_value
                        else:
                            total_sell_value += traded_value
                        total_traded_value += traded_value
                        total_trade_cost += trade_cost
            total_traded_value = total_buy_value + total_sell_value

        # ── Margin handling at trade_price (before day advance) ───────
        # Compute adjusted prices once for both maintenance checks and any
        # triggered margin adjustments.
        adjusted_trade = trade_price + self._get_perm_impact()

        if self.time % self.margin_adjust_period == 0:
            self._margin_adjust_long(trade_price, volatility, volume)
            self._margin_adjust_short(trade_price, volatility, volume)
        else:
            if (
                self._long_maintenance_from_adjusted(adjusted_trade)
                < self.maintenance_margin
            ):
                self._margin_adjust_long(trade_price, volatility, volume)
            if (
                self._short_maintenance_from_adjusted(adjusted_trade)
                < self.maintenance_margin
            ):
                self._margin_adjust_short(trade_price, volatility, volume)

        # ── Day advance ───────────────────────────────────────────────
        self.impact_model.end_day(self.date_list[self.time])

        new_price = self._prices_f64[min(self.time, self.max_step)]
        self._update_equities(new_price)

        current_total_equity = self.long_equity + self.short_equity

        # ── Paper reward: R_t = λ1 * profit + λ2 * risk ──────────────
        profit = current_total_equity - begin_total_asset
        self._equity_history.append(current_total_equity)
        risk = self._rolling_sharpe()
        reward = self.lambda_1 * profit + self.lambda_2 * risk

        self.total_asset = current_total_equity
        self.cash = max(self.long_cash - self.loan, 0.0)

        if done:
            self.episode_return = (
                self.total_asset / self.initial_total_asset
                if self.initial_total_asset > 0
                else 0.0
            )

        turnover = total_traded_value / self.total_asset if self.total_asset > 0 else 0
        info = {
            "turnover": turnover,
            "cost": total_trade_cost,
            "total_buy_value": total_buy_value,
            "total_sell_value": total_sell_value,
            "cash": self.cash,
            "trades": trades,
        }
        return self.get_state(new_price), reward, done, False, info

    # ── Batched trade execution ───────────────────────────────────────

    def _execute_batch_trades(
        self,
        trade_price: np.ndarray,
        volatility: np.ndarray,
        volume: np.ndarray,
        sell_idx: np.ndarray,
        buy_idx: np.ndarray,
        trade_shares: np.ndarray,
        turnover_percentiles: np.ndarray,
        trades: List[Dict],
    ) -> Tuple[float, float, float]:
        """Execute sells/covers first to free cash/limit, then buys/shorts in batch.

        Eliminates per-stock O(N) maintenance recomputation and per-stock Python
        loops while preserving margin warning gates, cash/limit caps, zero
        rejected-trade impact pollution, and identical trade-log schemas.
        """
        holdings_int = self.stocks.astype(np.int64)
        all_pos_prices = self._all_pos_prices
        all_pos_volume = self._all_pos_volume

        buy_val = 0.0
        sell_val = 0.0
        cost_sum = 0.0

        # Decompose orders into (1) releases (sell_long, cover_short) and
        # (2) opens (sell_short, buy_long).
        if sell_idx.size > 0:
            s_req = -trade_shares[sell_idx]  # positive magnitudes
            s_hold = holdings_int[sell_idx]
            s_p = trade_price[sell_idx]
            if all_pos_prices:
                sell_long_sh = np.minimum(s_req, np.maximum(s_hold, 0))
                open_short_sh = s_req - sell_long_sh
            else:
                valid_s_p = np.isfinite(s_p) & (s_p > 0.0)
                sell_long_sh = np.where(
                    valid_s_p, np.minimum(s_req, np.maximum(s_hold, 0)), 0
                )
                open_short_sh = np.where(valid_s_p, s_req - sell_long_sh, 0)

            # Phase 1a: batch sell_long (single-pass impact compute + commit)
            sl_mask = sell_long_sh > 0
            if sl_mask.any():
                sl_idx = sell_idx[sl_mask]
                sl_sh = sell_long_sh[sl_mask]
                sl_p = s_p[sl_mask]
                sl_v = volatility[sl_idx]
                sl_vol = volume[sl_idx]

                sl_costs, sl_shifts, sl_tr, sl_valid = (
                    self._batch_impact_eval_with_state(
                        sl_idx,
                        (-sl_sh).astype(np.float64),
                        sl_p,
                        sl_v,
                        sl_vol,
                        commit=False,
                    )
                )
                sl_notionals = sl_sh * sl_p
                sl_proceeds = sl_notionals - sl_costs
                ok_sl = sl_proceeds > 0.0
                if ok_sl.all():
                    exec_idx, exec_sh, exec_p, exec_v, exec_vol = (
                        sl_idx,
                        sl_sh,
                        sl_p,
                        sl_v,
                        sl_vol,
                    )
                    exec_not, exec_cost = sl_notionals, sl_costs
                    if self._is_exact_builtin_impact:
                        self._commit_batch_shifts(exec_idx, sl_shifts, sl_tr, sl_valid)
                    else:
                        exec_cost, _ = self._batch_impact_eval(
                            exec_idx,
                            (-exec_sh).astype(np.float64),
                            exec_p,
                            exec_v,
                            exec_vol,
                            commit=True,
                        )
                elif ok_sl.any():
                    exec_idx = sl_idx[ok_sl]
                    exec_sh = sl_sh[ok_sl]
                    exec_p = sl_p[ok_sl]
                    exec_v = sl_v[ok_sl]
                    exec_vol = sl_vol[ok_sl]
                    exec_not = sl_notionals[ok_sl]
                    exec_cost = sl_costs[ok_sl]
                    if self._is_exact_builtin_impact:
                        self._commit_batch_shifts(
                            exec_idx,
                            sl_shifts[ok_sl],
                            sl_tr[ok_sl] if sl_tr is not None else None,
                            sl_valid[ok_sl] if sl_valid is not None else None,
                        )
                    else:
                        exec_cost, _ = self._batch_impact_eval(
                            exec_idx,
                            (-exec_sh).astype(np.float64),
                            exec_p,
                            exec_v,
                            exec_vol,
                            commit=True,
                        )
                else:
                    exec_idx = np.empty(0, dtype=np.intp)

                if exec_idx.size > 0:
                    self.long_cash += float((exec_not - exec_cost).sum())
                    self.long_equity -= float(exec_cost.sum())
                    self.stocks[exec_idx] -= exec_sh
                    self.stocks_cool_down[exec_idx] = 0
                    not_sum = float(exec_not.sum())
                    c_sum = float(exec_cost.sum())
                    sell_val += not_sum
                    cost_sum += c_sum
                    povs = (
                        exec_sh / exec_vol
                        if all_pos_volume
                        else np.divide(
                            exec_sh,
                            exec_vol,
                            out=np.zeros(exec_idx.size, dtype=np.float64),
                            where=exec_vol > 0.0,
                        )
                    )
                    trades.extend(
                        {
                            "stock_idx": i_v,
                            "side": "sell",
                            "shares": sh_v,
                            "notional": sh_v * p_v,
                            "pov": pov_v,
                            "turnover_percentile": tp_v,
                        }
                        for i_v, sh_v, p_v, pov_v, tp_v in zip(
                            exec_idx.tolist(),
                            exec_sh.tolist(),
                            exec_p.tolist(),
                            povs.tolist(),
                            turnover_percentiles[exec_idx].tolist(),
                        )
                    )

        if buy_idx.size > 0:
            b_req = trade_shares[buy_idx]  # positive magnitudes
            b_hold = holdings_int[buy_idx]
            b_p = trade_price[buy_idx]
            if all_pos_prices:
                cover_short_sh = np.minimum(b_req, np.maximum(-b_hold, 0))
                buy_long_sh = b_req - cover_short_sh
            else:
                valid_b_p = np.isfinite(b_p) & (b_p > 0.0)
                cover_short_sh = np.where(
                    valid_b_p, np.minimum(b_req, np.maximum(-b_hold, 0)), 0
                )
                buy_long_sh = np.where(valid_b_p, b_req - cover_short_sh, 0)

            # Phase 1b: batch cover_short
            cs_mask = cover_short_sh > 0
            if cs_mask.any():
                cs_idx = buy_idx[cs_mask]
                cs_sh = cover_short_sh[cs_mask]
                cs_p = b_p[cs_mask]
                cs_v = volatility[cs_idx]
                cs_vol = volume[cs_idx]

                cs_costs, _ = self._batch_impact_eval(
                    cs_idx,
                    cs_sh.astype(np.float64),
                    cs_p,
                    cs_v,
                    cs_vol,
                    commit=True,
                )
                cs_notionals = cs_sh * cs_p
                self.short_limit += float(cs_notionals.sum())
                cs_cost_sum = float(cs_costs.sum())
                self.short_credit -= cs_cost_sum
                self.short_equity -= cs_cost_sum
                self.stocks[cs_idx] += cs_sh
                self.stocks_cool_down[cs_idx] = 0
                not_sum = float(cs_notionals.sum())
                buy_val += not_sum
                cost_sum += cs_cost_sum
                povs = (
                    cs_sh / cs_vol
                    if all_pos_volume
                    else np.divide(
                        cs_sh,
                        cs_vol,
                        out=np.zeros(cs_idx.size, dtype=np.float64),
                        where=cs_vol > 0.0,
                    )
                )
                trades.extend(
                    {
                        "stock_idx": i_v,
                        "side": "cover",
                        "shares": sh_v,
                        "notional": sh_v * p_v,
                        "pov": pov_v,
                        "turnover_percentile": tp_v,
                    }
                    for i_v, sh_v, p_v, pov_v, tp_v in zip(
                        cs_idx.tolist(),
                        cs_sh.tolist(),
                        cs_p.tolist(),
                        povs.tolist(),
                        turnover_percentiles[cs_idx].tolist(),
                    )
                )
        else:
            buy_long_sh = np.empty(0, dtype=np.int64)

        if sell_idx.size == 0:
            open_short_sh = np.empty(0, dtype=np.int64)

        # Phase 2a: batch open_short (pre-action short maintenance warning gate)
        if sell_idx.size > 0:
            os_mask = (open_short_sh > 0) & (self.stocks[sell_idx] <= 0.0)
            if not all_pos_prices:
                os_mask &= np.isfinite(s_p) & (s_p > 0.0)
            if os_mask.any() and self.short_limit > 0.0:
                adj_after_rel = trade_price + self._get_perm_impact()
                if (
                    self._short_maintenance_from_adjusted(adj_after_rel)
                    > self.maintenance_warning
                ):
                    os_idx = sell_idx[os_mask]
                    os_sh = open_short_sh[os_mask]
                    os_p = trade_price[os_idx]
                    os_v = volatility[os_idx]
                    os_vol = volume[os_idx]

                    os_notionals = os_sh * os_p
                    total_mv = float(os_notionals.sum())
                    if total_mv <= self.short_limit:
                        exec_idx, exec_sh, exec_p, exec_vol = (
                            os_idx,
                            os_sh,
                            os_p,
                            os_vol,
                        )
                        exec_not = os_notionals
                    else:
                        scale = self.short_limit / total_mv
                        scaled = np.floor(os_sh * scale).astype(np.int64)
                        keep = scaled > 0
                        exec_idx = os_idx[keep]
                        exec_sh = scaled[keep]
                        exec_p = os_p[keep]
                        exec_vol = os_vol[keep]
                        exec_not = exec_sh * exec_p

                    if exec_idx.size > 0:
                        os_costs, _ = self._batch_impact_eval(
                            exec_idx,
                            (-exec_sh).astype(np.float64),
                            exec_p,
                            (
                                os_v
                                if exec_idx.size == os_idx.size
                                else volatility[exec_idx]
                            ),
                            exec_vol,
                            commit=True,
                        )
                        mv_sum = float(exec_not.sum())
                        c_sum = float(os_costs.sum())
                        self.short_limit -= mv_sum
                        self.short_credit -= c_sum
                        self.short_equity -= c_sum
                        self.stocks[exec_idx] -= exec_sh
                        self.stocks_cool_down[exec_idx] = 0
                        sell_val += mv_sum
                        cost_sum += c_sum
                        povs = (
                            exec_sh / exec_vol
                            if all_pos_volume
                            else np.divide(
                                exec_sh,
                                exec_vol,
                                out=np.zeros(exec_idx.size, dtype=np.float64),
                                where=exec_vol > 0.0,
                            )
                        )
                        trades.extend(
                            {
                                "stock_idx": i_v,
                                "side": "short",
                                "shares": sh_v,
                                "notional": sh_v * p_v,
                                "pov": pov_v,
                                "turnover_percentile": tp_v,
                            }
                            for i_v, sh_v, p_v, pov_v, tp_v in zip(
                                exec_idx.tolist(),
                                exec_sh.tolist(),
                                exec_p.tolist(),
                                povs.tolist(),
                                turnover_percentiles[exec_idx].tolist(),
                            )
                        )

        # Phase 2b: batch buy_long (pre-action long maintenance warning + cash cap)
        if buy_idx.size > 0:
            bl_mask = (buy_long_sh > 0) & (self.stocks[buy_idx] >= 0.0)
            if not all_pos_prices:
                bl_mask &= np.isfinite(b_p) & (b_p > 0.0)
            if bl_mask.any() and self.long_cash > 0.0:
                adj_after_rel = trade_price + self._get_perm_impact()
                if (
                    self._long_maintenance_from_adjusted(adj_after_rel)
                    > self.maintenance_warning
                ):
                    bl_idx = buy_idx[bl_mask]
                    bl_sh = buy_long_sh[bl_mask]
                    bl_p = trade_price[bl_idx]
                    bl_v = volatility[bl_idx]
                    bl_vol = volume[bl_idx]

                    bl_notionals = bl_sh * bl_p
                    total_not = float(bl_notionals.sum())
                    exec_shifts: Optional[np.ndarray] = None
                    exec_tr: Optional[np.ndarray] = None
                    exec_valid: Optional[np.ndarray] = None
                    if total_not <= self.long_cash:
                        bl_costs, bl_shifts, bl_tr, bl_valid = (
                            self._batch_impact_eval_with_state(
                                bl_idx,
                                bl_sh.astype(np.float64),
                                bl_p,
                                bl_v,
                                bl_vol,
                                commit=False,
                            )
                        )
                        if total_not + float(bl_costs.sum()) <= self.long_cash:
                            exec_idx, exec_sh, exec_p, exec_vol = (
                                bl_idx,
                                bl_sh,
                                bl_p,
                                bl_vol,
                            )
                            exec_not, exec_cost = bl_notionals, bl_costs
                            exec_shifts, exec_tr, exec_valid = (
                                bl_shifts,
                                bl_tr,
                                bl_valid,
                            )
                        else:
                            scale = self.long_cash / (total_not + float(bl_costs.sum()))
                            scaled = np.floor(bl_sh * scale).astype(np.int64)
                            keep = scaled > 0
                            exec_idx = bl_idx[keep]
                            exec_sh = scaled[keep]
                            exec_p = bl_p[keep]
                            exec_vol = bl_vol[keep]
                            exec_not = exec_sh * exec_p
                            if exec_idx.size > 0:
                                exec_cost, exec_shifts, exec_tr, exec_valid = (
                                    self._batch_impact_eval_with_state(
                                        exec_idx,
                                        exec_sh.astype(np.float64),
                                        exec_p,
                                        volatility[exec_idx],
                                        exec_vol,
                                        commit=False,
                                    )
                                )
                            else:
                                exec_cost = np.empty(0, dtype=np.float64)
                    else:
                        scale = self.long_cash / total_not
                        scaled = np.floor(bl_sh * scale).astype(np.int64)
                        keep = scaled > 0
                        exec_idx = bl_idx[keep]
                        exec_sh = scaled[keep]
                        exec_p = bl_p[keep]
                        exec_vol = bl_vol[keep]
                        exec_not = exec_sh * exec_p
                        if exec_idx.size > 0:
                            exec_cost, exec_shifts, exec_tr, exec_valid = (
                                self._batch_impact_eval_with_state(
                                    exec_idx,
                                    exec_sh.astype(np.float64),
                                    exec_p,
                                    volatility[exec_idx],
                                    exec_vol,
                                    commit=False,
                                )
                            )
                            full_out = float(exec_not.sum() + exec_cost.sum())
                            if full_out > self.long_cash and full_out > 0.0:
                                scale2 = self.long_cash / full_out
                                exec_sh = np.floor(exec_sh * scale2).astype(np.int64)
                                keep2 = exec_sh > 0
                                exec_idx = exec_idx[keep2]
                                exec_sh = exec_sh[keep2]
                                exec_p = exec_p[keep2]
                                exec_vol = exec_vol[keep2]
                                exec_not = exec_sh * exec_p
                                if exec_idx.size > 0:
                                    exec_cost, exec_shifts, exec_tr, exec_valid = (
                                        self._batch_impact_eval_with_state(
                                            exec_idx,
                                            exec_sh.astype(np.float64),
                                            exec_p,
                                            volatility[exec_idx],
                                            exec_vol,
                                            commit=False,
                                        )
                                    )
                                else:
                                    exec_cost = np.empty(0, dtype=np.float64)
                        else:
                            exec_cost = np.empty(0, dtype=np.float64)

                    if exec_idx.size > 0:
                        not_sum = float(exec_not.sum())
                        c_sum = float(exec_cost.sum())
                        if not_sum + c_sum <= self.long_cash:
                            if self._is_exact_builtin_impact:
                                self._commit_batch_shifts(
                                    exec_idx, exec_shifts, exec_tr, exec_valid
                                )
                            else:
                                exec_cost, _ = self._batch_impact_eval(
                                    exec_idx,
                                    exec_sh.astype(np.float64),
                                    exec_p,
                                    volatility[exec_idx],
                                    exec_vol,
                                    commit=True,
                                )
                                c_sum = float(exec_cost.sum())
                            self.long_cash -= not_sum + c_sum
                            self.long_equity -= c_sum
                            self.stocks[exec_idx] += exec_sh
                            self.stocks_cool_down[exec_idx] = 0
                            buy_val += not_sum
                            cost_sum += c_sum
                            povs = (
                                exec_sh / exec_vol
                                if all_pos_volume
                                else np.divide(
                                    exec_sh,
                                    exec_vol,
                                    out=np.zeros(exec_idx.size, dtype=np.float64),
                                    where=exec_vol > 0.0,
                                )
                            )
                            trades.extend(
                                {
                                    "stock_idx": i_v,
                                    "side": "buy",
                                    "shares": sh_v,
                                    "notional": sh_v * p_v,
                                    "pov": pov_v,
                                    "turnover_percentile": tp_v,
                                }
                                for i_v, sh_v, p_v, pov_v, tp_v in zip(
                                    exec_idx.tolist(),
                                    exec_sh.tolist(),
                                    exec_p.tolist(),
                                    povs.tolist(),
                                    turnover_percentiles[exec_idx].tolist(),
                                )
                            )

        return buy_val, sell_val, cost_sum

    # ── Trade execution (single-stock helpers, preserved for compatibility) ─

    def _execute_trade(
        self,
        i: int,
        trade_size: int,
        price: np.ndarray,
        volatility: np.ndarray,
        volume: np.ndarray,
    ) -> Tuple[float, float, list]:
        """Execute a trade with automatic position flipping.

        Replaces the paper's Position Fusion Module (Section 4.3.1):
        positive trade_size first covers short then buys long;
        negative trade_size first sells long then opens short.
        """
        if trade_size == 0:
            return 0.0, 0.0, []

        total_value = 0.0
        total_cost = 0.0
        trade_sides = []
        current_holding = int(self.stocks[i])

        if trade_size > 0:  # Buy direction: cover short, then buy long
            if current_holding < 0:
                shares_to_cover = min(trade_size, -current_holding)
                val, cost = self._cover_short(
                    i, shares_to_cover, price, volatility, volume
                )
                total_value += val
                total_cost += cost
                if val > 0:
                    trade_sides.append({"side": "cover", "shares": shares_to_cover})
                trade_size -= shares_to_cover
            if trade_size > 0:
                val, cost = self._buy_long(i, trade_size, price, volatility, volume)
                total_value += val
                total_cost += cost
                if val > 0:
                    trade_sides.append({"side": "buy", "shares": trade_size})
        else:  # Sell direction: sell long, then open short
            abs_trade = abs(trade_size)
            if current_holding > 0:
                shares_to_sell = min(abs_trade, current_holding)
                val, cost = self._sell_long(
                    i, shares_to_sell, price, volatility, volume
                )
                total_value += val
                total_cost += cost
                if val > 0:
                    trade_sides.append({"side": "sell", "shares": shares_to_sell})
                abs_trade -= shares_to_sell
            if abs_trade > 0:
                val, cost = self._sell_short(i, abs_trade, price, volatility, volume)
                total_value += val
                total_cost += cost
                if val > 0:
                    trade_sides.append({"side": "short", "shares": abs_trade})

        if total_value > 0:
            self.stocks_cool_down[i] = 0
        return total_value, total_cost, trade_sides

    def _rollback_single_impact(
        self,
        symbol: str,
        was_in_perm: bool,
        prev_perm: float,
        has_transient: bool,
        prev_transient: Optional[float],
    ) -> None:
        if hasattr(self.impact_model, "_perm_state"):
            if was_in_perm:
                self.impact_model._perm_state[symbol] = prev_perm
            else:
                self.impact_model._perm_state.pop(symbol, None)
        if has_transient:
            if prev_transient is None:
                self.impact_model._transient_states.pop(symbol, None)
            else:
                self.impact_model._transient_states[symbol] = prev_transient

    # ── Long position trades ──────────────────────────────────────────

    def _buy_long(
        self,
        i: int,
        shares: int,
        price: np.ndarray,
        volatility: np.ndarray,
        volume: np.ndarray,
    ) -> Tuple[float, float]:
        """Buy long: cash decreases, holdings increase.

        Pre-action constraint (Section 4.3.3): blocked when long maintenance
        ratio falls below the warning level (40%).
        """
        if self._check_long_maintenance(price) <= self.maintenance_warning:
            return 0.0, 0.0
        p_i = float(price[i])
        if not np.isfinite(p_i) or p_i <= 0.0 or shares <= 0 or self.long_cash <= 0.0:
            return 0.0, 0.0

        max_affordable = int(self.long_cash // p_i)
        shares = min(int(shares), max_affordable)
        if shares <= 0:
            return 0.0, 0.0

        symbol = self.stock_symbols[i]
        if self._can_preview_batch:
            idx_arr = np.array([i], dtype=np.intp)
            sh_arr = np.array([float(shares)], dtype=np.float64)
            p_arr = np.array([p_i], dtype=np.float64)
            v_arr = np.array([float(volatility[i])], dtype=np.float64)
            vol_arr = np.array([float(volume[i])], dtype=np.float64)
            est_cost_arr, _ = self._batch_impact_eval(
                idx_arr, sh_arr, p_arr, v_arr, vol_arr, commit=False
            )
            impact_cost = float(est_cost_arr[0])
            notional = shares * p_i
            if not (notional + impact_cost <= self.long_cash):
                return 0.0, 0.0
            self._batch_impact_eval(idx_arr, sh_arr, p_arr, v_arr, vol_arr, commit=True)
        else:
            has_perm = hasattr(self.impact_model, "_perm_state")
            was_in_perm = symbol in self.impact_model._perm_state if has_perm else False
            prev_perm = self.impact_model.get_perm_state(symbol)
            has_transient = hasattr(self.impact_model, "_transient_states")
            prev_transient = (
                self.impact_model._transient_states.get(symbol, None)
                if has_transient
                else None
            )
            impact = self.impact_model.apply_trade(
                shares, p_i, float(volatility[i]), float(volume[i]), symbol
            )
            impact_cost = float(impact.cost)
            notional = shares * p_i
            if not (notional + impact_cost <= self.long_cash):
                self._rollback_single_impact(
                    symbol, was_in_perm, prev_perm, has_transient, prev_transient
                )
                return 0.0, 0.0

        self.long_cash -= notional + impact_cost
        self.long_equity -= impact_cost
        self.stocks[i] += shares
        return notional, impact_cost

    def _sell_long(
        self,
        i: int,
        shares: int,
        price: np.ndarray,
        volatility: np.ndarray,
        volume: np.ndarray,
    ) -> Tuple[float, float]:
        """Sell long: cash increases, holdings decrease."""
        shares = min(int(shares), max(int(self.stocks[i]), 0))
        p_i = float(price[i])
        if shares <= 0 or not np.isfinite(p_i) or p_i <= 0.0:
            return 0.0, 0.0

        symbol = self.stock_symbols[i]
        notional = shares * p_i
        if self._can_preview_batch:
            idx_arr = np.array([i], dtype=np.intp)
            sh_arr = np.array([float(-shares)], dtype=np.float64)
            p_arr = np.array([p_i], dtype=np.float64)
            v_arr = np.array([float(volatility[i])], dtype=np.float64)
            vol_arr = np.array([float(volume[i])], dtype=np.float64)
            est_cost_arr, _ = self._batch_impact_eval(
                idx_arr, sh_arr, p_arr, v_arr, vol_arr, commit=False
            )
            impact_cost = float(est_cost_arr[0])
            if not (notional - impact_cost > 0.0):
                return 0.0, 0.0
            self._batch_impact_eval(idx_arr, sh_arr, p_arr, v_arr, vol_arr, commit=True)
        else:
            has_perm = hasattr(self.impact_model, "_perm_state")
            was_in_perm = symbol in self.impact_model._perm_state if has_perm else False
            prev_perm = self.impact_model.get_perm_state(symbol)
            has_transient = hasattr(self.impact_model, "_transient_states")
            prev_transient = (
                self.impact_model._transient_states.get(symbol, None)
                if has_transient
                else None
            )
            impact = self.impact_model.apply_trade(
                -shares, p_i, float(volatility[i]), float(volume[i]), symbol
            )
            impact_cost = float(impact.cost)
            if not (notional - impact_cost > 0.0):
                self._rollback_single_impact(
                    symbol, was_in_perm, prev_perm, has_transient, prev_transient
                )
                return 0.0, 0.0

        self.long_cash += notional - impact_cost
        self.long_equity -= impact_cost
        self.stocks[i] -= shares
        return notional, impact_cost

    # ── Short position trades ─────────────────────────────────────────

    def _sell_short(
        self,
        i: int,
        shares: int,
        price: np.ndarray,
        volatility: np.ndarray,
        volume: np.ndarray,
    ) -> Tuple[float, float]:
        """Open/increase short: limit decreases, holdings go more negative.

        Pre-action constraint (Section 4.3.3): blocked when short maintenance
        ratio falls below the warning level (40%).
        """
        if self._check_short_maintenance(price) <= self.maintenance_warning:
            return 0.0, 0.0
        p_i = float(price[i])
        if not np.isfinite(p_i) or p_i <= 0.0 or shares <= 0 or self.short_limit <= 0.0:
            return 0.0, 0.0

        market_value = shares * p_i
        if market_value > self.short_limit:
            shares = int(self.short_limit // p_i)
            if shares <= 0:
                return 0.0, 0.0
            market_value = shares * p_i

        impact = self.impact_model.apply_trade(
            -shares, p_i, float(volatility[i]), float(volume[i]), self.stock_symbols[i]
        )

        self.short_limit -= market_value
        self.short_credit -= float(impact.cost)
        self.short_equity -= float(impact.cost)
        self.stocks[i] -= shares
        return market_value, float(impact.cost)

    def _cover_short(
        self,
        i: int,
        shares: int,
        price: np.ndarray,
        volatility: np.ndarray,
        volume: np.ndarray,
    ) -> Tuple[float, float]:
        """Close/reduce short: limit increases, holdings go less negative."""
        short_held = max(int(-self.stocks[i]), 0)
        shares = min(int(shares), short_held)
        p_i = float(price[i])
        if shares <= 0 or not np.isfinite(p_i) or p_i <= 0.0:
            return 0.0, 0.0

        impact = self.impact_model.apply_trade(
            shares, p_i, float(volatility[i]), float(volume[i]), self.stock_symbols[i]
        )

        market_value = shares * p_i
        self.short_limit += market_value
        self.short_credit -= float(impact.cost)
        self.short_equity -= float(impact.cost)
        self.stocks[i] += shares
        return market_value, float(impact.cost)

    # ── Equity accounting (paper Section 4.2.1) ──────────────────────

    def _update_equities(self, price: np.ndarray) -> None:
        """Full equity recalculation from current prices.

        e^l = b^l + m^l - l^l   (cash + long_market - loan)
        e^s = b^s - l^s - m^s   (credit - limit - short_market)
        """
        adjusted = price + self._get_perm_impact()

        long_mv = float(np.dot(np.maximum(self.stocks, 0.0), adjusted))
        self.long_equity = self.long_cash + long_mv - self.loan

        short_mv = float(-np.dot(np.minimum(self.stocks, 0.0), adjusted))
        self.short_equity = self.short_credit - self.short_limit - short_mv

    def _calculate_total_equity(self, price: np.ndarray) -> float:
        self._update_equities(price)
        return self.long_equity + self.short_equity

    # ── Margin Adjustment Module — Long (paper Section 4.3.2) ─────────

    def _margin_adjust_long(
        self,
        price: np.ndarray,
        volatility: np.ndarray,
        volume: np.ndarray,
    ) -> None:
        """Periodic buying-power re-alignment for the long position.

        Compares loan against target equity.
        Scenario 1 — profit: borrow more (increase cash and loan).
        Scenario 2 — loss:  return cash, or liquidate from smallest first,
        repaying loan strictly from actual realized proceeds so equity
        accounting remains conserved even in underwater/deficit liquidations.
        """
        self._update_equities(price)
        loan_diff = self.long_equity - self.loan

        if loan_diff > 0:
            # Profit: can borrow more cash
            self.loan = self.long_equity
            self.long_cash += loan_diff
        elif loan_diff < 0:
            # Loss: must reduce loan
            shortfall = abs(loan_diff)
            if self.long_cash >= shortfall:
                self.long_cash -= shortfall
                self.loan -= shortfall
            else:
                init_cash_used = max(float(self.long_cash), 0.0)
                remaining = shortfall - init_cash_used
                self.long_cash = float(self.long_cash) - init_cash_used

                adjusted = price + self._get_perm_impact()
                long_indices = np.flatnonzero(self.stocks > 0)
                if long_indices.size > 0:
                    values = self.stocks[long_indices] * adjusted[long_indices]
                    ordered = long_indices[np.argsort(values)]

                    if self._can_preview_batch:
                        sell_sh = self.stocks[ordered].astype(np.int64)
                        o_p = price[ordered]
                        o_v = volatility[ordered]
                        o_vol = volume[ordered]
                        liq_costs, _ = self._batch_impact_eval(
                            ordered,
                            (-sell_sh).astype(np.float64),
                            o_p,
                            o_v,
                            o_vol,
                            commit=False,
                        )
                        liq_not = sell_sh * o_p
                        ok = (o_p > 0.0) & (liq_not - liq_costs > 0.0)
                        if ok.any():
                            cand_idx = ordered[ok]
                            cand_sh = sell_sh[ok]
                            cand_p = o_p[ok]
                            cand_v = o_v[ok]
                            cand_vol = o_vol[ok]
                            cand_not = liq_not[ok]
                            cand_cost = liq_costs[ok]
                            cand_proc = cand_not - cand_cost

                            # Liquidate smallest-first only until proceeds cover remaining
                            cum_proc = np.cumsum(cand_proc)
                            k_need = min(
                                int(np.searchsorted(cum_proc, remaining, side="left"))
                                + 1,
                                cand_idx.size,
                            )
                            e_idx = cand_idx[:k_need]
                            e_sh = cand_sh[:k_need]
                            e_p = cand_p[:k_need]
                            e_v = cand_v[:k_need]
                            e_vol = cand_vol[:k_need]
                            self._batch_impact_eval(
                                e_idx,
                                (-e_sh).astype(np.float64),
                                e_p,
                                e_v,
                                e_vol,
                                commit=True,
                            )
                            self.long_cash += float(cand_proc[:k_need].sum())
                            self.long_equity -= float(cand_cost[:k_need].sum())
                            self.stocks[e_idx] -= e_sh
                    else:
                        proceeds_accum = 0.0
                        for idx in ordered:
                            n_sell = int(self.stocks[idx])
                            if n_sell <= 0:
                                continue
                            before_cash = float(self.long_cash)
                            self._sell_long(int(idx), n_sell, price, volatility, volume)
                            delta = float(self.long_cash) - before_cash
                            if delta > 0.0:
                                proceeds_accum += delta
                                if proceeds_accum >= remaining:
                                    break

                repay_from_liq = min(remaining, max(float(self.long_cash), 0.0))
                self.long_cash -= repay_from_liq
                self.loan -= init_cash_used + repay_from_liq

        self._update_equities(price)

    # ── Margin Adjustment Module — Short (paper Section 4.3.2) ────────

    def _margin_adjust_short(
        self,
        price: np.ndarray,
        volatility: np.ndarray,
        volume: np.ndarray,
    ) -> None:
        """Periodic credit/limit re-alignment for the short position.

        Compares current borrow usage (limit + short_market) against
        target k * equity.
        Scenario 1 — profit: increase limit and credit.
        Scenario 2 — loss:  reduce limit/credit, or cover from smallest first,
        stopping as soon as released limit satisfies the shortfall, and reducing
        credit strictly in lockstep with retired limit so equity accounting
        remains conserved even in underwater/deficit liquidations.
        """
        self._update_equities(price)
        adjusted = price + self._get_perm_impact()

        short_mv = float(-np.dot(np.minimum(self.stocks, 0.0), adjusted))
        borrow_used = self.short_limit + short_mv
        max_borrow = self.margin_rate * self.short_equity
        borrow_diff = max_borrow - borrow_used

        if borrow_diff > 0:
            # Profit: can short more
            self.short_limit += borrow_diff
            self.short_credit += borrow_diff
        elif borrow_diff < 0:
            # Loss: must reduce borrowing
            shortfall = abs(borrow_diff)
            if self.short_limit >= shortfall:
                self.short_limit -= shortfall
                self.short_credit -= shortfall
            else:
                init_limit_used = max(float(self.short_limit), 0.0)
                remaining = shortfall - init_limit_used
                self.short_limit = float(self.short_limit) - init_limit_used
                self.short_credit -= init_limit_used

                short_indices = np.flatnonzero(self.stocks < 0)
                if short_indices.size > 0:
                    values = np.abs(
                        self.stocks[short_indices] * adjusted[short_indices]
                    )
                    ordered = short_indices[np.argsort(values)]

                    cover_sh = (-self.stocks[ordered]).astype(np.int64)
                    pos_mask = (cover_sh > 0) & (price[ordered] > 0.0)
                    if pos_mask.any():
                        cand_idx = ordered[pos_mask]
                        cand_sh = cover_sh[pos_mask]
                        cand_p = price[cand_idx]
                        cand_v = volatility[cand_idx]
                        cand_vol = volume[cand_idx]

                        # Cover smallest-first only until released limit covers remaining
                        cum_not = np.cumsum(cand_sh * cand_p)
                        k_need = min(
                            int(np.searchsorted(cum_not, remaining, side="left")) + 1,
                            cand_idx.size,
                        )
                        e_idx = cand_idx[:k_need]
                        e_sh = cand_sh[:k_need]
                        e_p = cand_p[:k_need]
                        e_v = cand_v[:k_need]
                        e_vol = cand_vol[:k_need]
                        e_costs, _ = self._batch_impact_eval(
                            e_idx,
                            e_sh.astype(np.float64),
                            e_p,
                            e_v,
                            e_vol,
                            commit=True,
                        )
                        e_not = e_sh * e_p
                        self.short_limit += float(e_not.sum())
                        e_sum = float(e_costs.sum())
                        self.short_credit -= e_sum
                        self.short_equity -= e_sum
                        self.stocks[e_idx] += e_sh

                repay_from_cover = min(remaining, max(float(self.short_limit), 0.0))
                self.short_limit -= repay_from_cover
                self.short_credit -= repay_from_cover

        self._update_equities(price)

    # ── State construction (paper Section 4.2.1) ──────────────────────

    def get_state(self, price: np.ndarray) -> np.ndarray:
        """Build observation vector, scaled by 2**-12.

        S_t = [cash, loan, long_equity, limit, credit, short_equity,
               prices(N), holdings(N), perm_impact(N), cooldown(N), tech(T)]
        """
        scale = 2.0**-12
        n = self.stock_dim
        out = np.empty(self.state_dim, dtype=np.float32)
        out[0] = self.long_cash * scale
        out[1] = self.loan * scale
        out[2] = self.long_equity * scale
        out[3] = self.short_limit * scale
        out[4] = self.short_credit * scale
        out[5] = self.short_equity * scale
        out[6 : 6 + n] = np.asarray(price, dtype=np.float64) * scale
        out[6 + n : 6 + 2 * n] = self.stocks * scale
        out[6 + 2 * n : 6 + 3 * n] = self._get_perm_impact() * scale
        out[6 + 3 * n : 6 + 4 * n] = self.stocks_cool_down
        out[6 + 4 * n :] = self.tech_array[min(self.time, self.max_step)]
        return out

    def render(self, mode="human"):
        return self.total_asset
