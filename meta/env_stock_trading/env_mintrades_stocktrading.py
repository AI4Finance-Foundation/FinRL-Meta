from __future__ import annotations

from typing import List
from typing import Optional
from typing import Tuple

import gymnasium as gym
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gymnasium import spaces
from gymnasium.utils import seeding

matplotlib.use("Agg")


class StockTradingEnvMinTrades(gym.Env):
    """
    A stock trading env for OpenAI gym / Gymnasium.

    Implements StockTradingEnv with a custom reward function based on Sharpe Ratio,
    Profit Factor, and a minimum trading activity constraint requiring at least
    ``min_trade_factor`` (default 75%) of trading steps to execute a trade.
    """

    metadata = {"render.modes": ["human"]}

    def __init__(
        self,
        df: pd.DataFrame,
        stock_dim: int,
        hmax: int,
        initial_amount: float,
        num_stock_shares: List[float],
        buy_cost_pct: List[float],
        sell_cost_pct: List[float],
        reward_scaling: float,
        state_space: int,
        action_space: int,
        tech_indicator_list: List[str],
        min_trade_factor: float = 0.75,
        turbulence_threshold: Optional[float] = None,
        risk_indicator_col: str = "turbulence",
        make_plots: bool = False,
        print_verbosity: int = 10,
        day: int = 0,
        initial: bool = True,
        previous_state: Optional[List[float]] = None,
        model_name: str = "",
        mode: str = "",
        iteration: str = "",
    ):
        self.day = day
        self.df = df
        self.stock_dim = stock_dim
        self.hmax = hmax
        self.num_stock_shares = list(num_stock_shares)
        self.initial_amount = float(initial_amount)
        self.buy_cost_pct = np.asarray(buy_cost_pct, dtype=np.float64)
        self.sell_cost_pct = np.asarray(sell_cost_pct, dtype=np.float64)
        self.reward_scaling = reward_scaling
        self.state_space = state_space
        self.action_space_dim = action_space
        self.tech_indicator_list = list(tech_indicator_list)
        self.action_space = spaces.Box(low=-1, high=1, shape=(action_space,))
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(state_space,)
        )
        self.terminal = False
        self.make_plots = make_plots
        self.print_verbosity = print_verbosity
        self.min_trade_factor = min_trade_factor
        self.turbulence_threshold = turbulence_threshold
        self.risk_indicator_col = risk_indicator_col
        self.initial = initial
        self.previous_state = [] if previous_state is None else list(previous_state)
        self.model_name = model_name
        self.mode = mode
        self.iteration = iteration

        self._preindex_panel()

        self._min_state_dim = (
            1 + 2 * self.stock_dim + len(self.tech_indicator_list) * self.stock_dim
        )
        self._state_dim_alloc = max(self.state_space, self._min_state_dim)
        self.state = self._initiate_state()

        # Initialize episode metrics & incremental reward accumulators
        self.reward = 0.0
        self.turbulence = 0.0
        self.cost = 0.0
        self.trades = 0
        self.unique_trades = 0
        self.episode = 0
        self.step_count = 0

        self._reset_incremental_stats()
        self.state_memory: List[np.ndarray] = []
        self.rewards_memory: List[float] = []
        self.actions_memory: List[np.ndarray] = []
        self.trade_history: List[dict] = []
        self.trade_days: set = set()

        initial_total_asset = self._compute_initial_total_asset()
        self.asset_memory: List[float] = [initial_total_asset]
        self.date_memory: List = [self._get_date()]
        self._seed()

    def _preindex_panel(self) -> None:
        """Pre-index DataFrame rows into contiguous NumPy arrays once in __init__.

        Eliminates per-step ``df.loc[day, :]``, ``df.tic.unique()``, and
        ``sum([tech.tolist() ...], [])`` overhead while preserving exact
        day ordering, ticker alignment, and single- vs multi-ticker semantics.
        """
        idx = self.df.index
        if isinstance(idx, pd.DatetimeIndex) or pd.api.types.is_numeric_dtype(
            idx.dtype
        ):
            sort_days = not idx.is_monotonic_increasing
        else:
            sort_days = False
        index_codes, unique_days = pd.factorize(
            idx, sort=sort_days, use_na_sentinel=True
        )
        valid_mask = index_codes >= 0
        all_valid_index = bool(valid_mask.all())
        num_days = len(unique_days)
        self._unique_days = unique_days
        self._num_days = num_days

        num_tics = (
            int(self.df["tic"].nunique())
            if "tic" in self.df.columns
            else self.stock_dim
        )
        self._num_unique_tics = num_tics
        self._is_multi_tic = num_tics > 1

        close_arr = self.df["close"].to_numpy(
            dtype=np.float64, na_value=np.nan, copy=False
        )
        num_techs = len(self.tech_indicator_list)
        if num_techs > 0:
            tech_raw = self.df[self.tech_indicator_list].to_numpy(
                dtype=np.float64, na_value=np.nan, copy=False
            )
        else:
            tech_raw = np.empty((len(self.df), 0), dtype=np.float64)

        has_risk = self.risk_indicator_col in self.df.columns
        risk_raw = (
            self.df[self.risk_indicator_col].to_numpy(
                dtype=np.float64, na_value=np.nan, copy=False
            )
            if has_risk
            else None
        )

        if all_valid_index and num_days > 0:
            counts = np.bincount(index_codes, minlength=num_days)
        else:
            counts = np.zeros(num_days, dtype=np.int64)

        is_contiguous_panel = False
        if (
            all_valid_index
            and num_days > 0
            and num_tics > 1
            and bool(np.all(counts == self.stock_dim))
        ):
            if num_days == 1 or bool(
                np.array_equal(
                    index_codes.reshape(num_days, self.stock_dim),
                    np.broadcast_to(
                        np.arange(num_days, dtype=np.intp)[:, None],
                        (num_days, self.stock_dim),
                    ),
                )
            ):
                if "tic" in self.df.columns:
                    tic_codes, _ = pd.factorize(
                        self.df["tic"], sort=False, use_na_sentinel=True
                    )
                    tic_2d = tic_codes.reshape(num_days, self.stock_dim)
                    if bool((tic_2d >= 0).all()) and (
                        num_days == 1 or bool(np.all(tic_2d == tic_2d[0]))
                    ):
                        is_contiguous_panel = True
                else:
                    is_contiguous_panel = True

        if is_contiguous_panel:
            # Contiguous panel fast path (standard FinRL day-grouped DataFrame)
            self._close_panel = np.ascontiguousarray(
                close_arr.reshape(num_days, self.stock_dim)
            )
            if num_techs > 0:
                self._tech_panel = np.ascontiguousarray(
                    tech_raw.reshape(num_days, self.stock_dim, num_techs).transpose(
                        0, 2, 1
                    )
                )
            else:
                self._tech_panel = np.empty(
                    (num_days, 0, self.stock_dim), dtype=np.float64
                )

            first_rows = np.arange(num_days, dtype=np.intp) * self.stock_dim
            self._dates = self.df["date"].to_numpy()[first_rows].tolist()
            if "tic" in self.df.columns:
                self._tics = self.df["tic"].to_numpy()[: self.stock_dim].copy()
            else:
                self._tics = np.array([f"STK{i}" for i in range(self.stock_dim)])
            self._turbulence_panel = (
                risk_raw[first_rows].copy() if risk_raw is not None else None
            )
        elif (
            all_valid_index
            and num_days > 0
            and num_tics <= 1
            and num_days == len(self.df)
            and self.stock_dim == 1
            and bool(np.array_equal(index_codes, np.arange(num_days, dtype=np.intp)))
        ):
            # Single-ticker DataFrame fast path (one row per day in chronological order)
            self._close_panel = np.ascontiguousarray(close_arr.reshape(num_days, 1))
            if num_techs > 0:
                self._tech_panel = np.ascontiguousarray(
                    tech_raw.reshape(num_days, 1, num_techs).transpose(0, 2, 1)
                )
            else:
                self._tech_panel = np.empty((num_days, 0, 1), dtype=np.float64)
            self._dates = self.df["date"].to_numpy().tolist()
            if "tic" in self.df.columns:
                self._tics = self.df["tic"].to_numpy()[:1].copy()
            else:
                self._tics = np.array(["STK0"])
            self._turbulence_panel = risk_raw.copy() if risk_raw is not None else None
        else:
            # General fallback for arbitrary/unaligned day groupings (filters out index_code == -1)
            self._close_panel = np.full(
                (num_days, self.stock_dim), np.nan, dtype=np.float64
            )
            self._tech_panel = np.zeros(
                (num_days, num_techs, self.stock_dim), dtype=np.float64
            )
            self._turbulence_panel = (
                np.zeros(num_days, dtype=np.float64) if risk_raw is not None else None
            )
            date_vals = self.df["date"].to_numpy()
            tic_vals = self.df["tic"].to_numpy() if "tic" in self.df.columns else None
            self._dates = [None] * num_days
            self._tics = np.array([f"STK{i}" for i in range(self.stock_dim)])

            if all_valid_index:
                valid_pos = np.arange(len(self.df), dtype=np.intp)
                valid_codes = index_codes
            else:
                valid_pos = np.flatnonzero(valid_mask)
                valid_codes = index_codes[valid_pos]

            if valid_pos.size > 0:
                order = np.argsort(valid_codes, kind="stable")
                ordered_pos = valid_pos[order]
                sorted_codes = valid_codes[order]

                tic_codes = None
                if tic_vals is not None:
                    tic_codes, unique_tics = pd.factorize(
                        tic_vals[ordered_pos], sort=False, use_na_sentinel=True
                    )
                    n_ut = min(len(unique_tics), self.stock_dim)
                    if n_ut == self.stock_dim:
                        self._tics = unique_tics[: self.stock_dim].copy()
                    else:
                        padded_tics = np.empty(self.stock_dim, dtype=object)
                        if n_ut > 0:
                            padded_tics[:n_ut] = unique_tics[:n_ut]
                        for i in range(n_ut, self.stock_dim):
                            padded_tics[i] = f"STK{i}"
                        self._tics = padded_tics

                starts = np.searchsorted(sorted_codes, np.arange(num_days))
                ends = np.searchsorted(sorted_codes, np.arange(num_days), side="right")
                for d in range(num_days):
                    rows = ordered_pos[starts[d] : ends[d]]
                    if rows.size == 0:
                        continue
                    if tic_codes is not None:
                        day_codes = tic_codes[starts[d] : ends[d]]
                        valid_day = (day_codes >= 0) & (day_codes < self.stock_dim)
                        if not valid_day.any():
                            continue
                        v_rows = rows[valid_day]
                        v_cols = day_codes[valid_day]
                        self._close_panel[d, v_cols] = close_arr[v_rows]
                        if num_techs > 0:
                            self._tech_panel[d][:, v_cols] = tech_raw[v_rows].T
                        if risk_raw is not None:
                            self._turbulence_panel[d] = risk_raw[v_rows[0]]
                        self._dates[d] = date_vals[v_rows[0]]
                    else:
                        n_rows = min(rows.size, self.stock_dim)
                        self._close_panel[d, :n_rows] = close_arr[rows[:n_rows]]
                        if num_techs > 0:
                            self._tech_panel[d, :, :n_rows] = tech_raw[rows[:n_rows]].T
                        if risk_raw is not None:
                            self._turbulence_panel[d] = risk_raw[rows[0]]
                        self._dates[d] = date_vals[rows[0]]

        # Backward-compatibility attribute without keeping a full slice per step
        self._day_idx = self._resolve_day_index(self.day)

    def _resolve_day_index(self, day: int) -> int:
        if self._num_days == 0:
            return 0
        unique_days = self._unique_days
        if 0 <= day < self._num_days and unique_days[day] == day:
            return day
        pos = np.where(unique_days == day)[0]
        if pos.size > 0:
            return int(pos[0])
        if 0 <= day < self._num_days:
            return day
        return min(max(day, 0), self._num_days - 1)

    @property
    def data(self):
        """Lazy slice of ``self.df`` at the current day for backward compatibility."""
        if self._num_days == 0:
            return self.df.iloc[0:0]
        return self.df.loc[self._unique_days[self._day_idx], :]

    def _reset_incremental_stats(self) -> None:
        self._ret_offset = 1
        self._ret_n = 0
        self._ret_mean = 0.0
        self._ret_m2 = 0.0

        self._th_offset = 0
        self._total_profit = 0.0
        self._total_loss = 0.0
        self._has_profit = False
        self._has_loss = False

    def _sync_incremental_stats(self) -> None:
        """Incrementally update Welford return stats and trade profit/loss totals in O(1) amortized."""
        assets = self.asset_memory
        n_assets = len(assets)
        if n_assets < self._ret_offset:
            # External reset/replacement of asset_memory
            self._ret_offset = 1
            self._ret_n = 0
            self._ret_mean = 0.0
            self._ret_m2 = 0.0

        if self._ret_offset < n_assets:
            ret_n = self._ret_n
            ret_mean = self._ret_mean
            ret_m2 = self._ret_m2
            prev_v = float(assets[self._ret_offset - 1])
            for idx in range(self._ret_offset, n_assets):
                curr_v = float(assets[idx])
                if prev_v > 0.0 and np.isfinite(curr_v) and np.isfinite(prev_v):
                    r = (curr_v - prev_v) / prev_v
                    ret_n += 1
                    delta = r - ret_mean
                    ret_mean += delta / ret_n
                    ret_m2 += delta * (r - ret_mean)
                prev_v = curr_v
            self._ret_offset = n_assets
            self._ret_n = ret_n
            self._ret_mean = ret_mean
            self._ret_m2 = ret_m2

        th = self.trade_history
        n_th = len(th)
        if n_th < self._th_offset:
            self._th_offset = 0
            self._total_profit = 0.0
            self._total_loss = 0.0
            self._has_profit = False
            self._has_loss = False

        if self._th_offset < n_th:
            tot_p = self._total_profit
            tot_l = self._total_loss
            has_p = self._has_profit
            has_l = self._has_loss
            for idx in range(self._th_offset, n_th):
                p = th[idx]["profit"]
                if p > 0:
                    tot_p += p
                    has_p = True
                elif p < 0:
                    tot_l += p
                    has_l = True
            self._th_offset = n_th
            self._total_profit = tot_p
            self._total_loss = tot_l
            self._has_profit = has_p
            self._has_loss = has_l

    @staticmethod
    def _portfolio_total_asset(
        cash: float, prices: np.ndarray, shares: np.ndarray
    ) -> float:
        held = shares != 0.0
        if held.all():
            return float(cash + np.dot(prices, shares))
        if held.any():
            return float(cash + np.dot(prices[held], shares[held]))
        return float(cash)

    def _compute_initial_total_asset(self) -> float:
        if self.initial:
            prices = self.state[1 : 1 + self.stock_dim]
            shares = self.state[1 + self.stock_dim : 1 + 2 * self.stock_dim]
            return self._portfolio_total_asset(float(self.state[0]), prices, shares)
        prices = self.state[1 : 1 + self.stock_dim]
        prev_shares = np.asarray(
            self.previous_state[1 + self.stock_dim : 1 + 2 * self.stock_dim],
            dtype=np.float64,
        )
        return self._portfolio_total_asset(
            float(self.previous_state[0]), prices, prev_shares
        )

    def _sell_stock(self, index: int, action: float) -> float:
        price = float(self.state[index + 1])
        held = float(self.state[index + self.stock_dim + 1])
        if price <= 0.0 or not np.isfinite(price) or held <= 0.0:
            return 0.0

        if (
            self.turbulence_threshold is not None
            and self.turbulence >= self.turbulence_threshold
        ):
            sell_num_shares = held
        else:
            if action >= 0:
                return 0.0
            sell_num_shares = min(abs(action), held)

        if sell_num_shares <= 0.0:
            return 0.0

        sell_amount = price * sell_num_shares * (1.0 - float(self.sell_cost_pct[index]))
        trade_profit = (price - price) * sell_num_shares
        if sell_num_shares > 0:
            self.trade_history.append({"profit": trade_profit})
            self.trade_days.add(self._get_date())
        self.state[0] += sell_amount
        self.state[index + self.stock_dim + 1] -= sell_num_shares
        self.cost += price * sell_num_shares * float(self.sell_cost_pct[index])
        self.trades += 1
        return sell_num_shares

    def _buy_stock(self, index: int, action: float) -> float:
        if action <= 0:
            return 0.0
        if (
            self.turbulence_threshold is not None
            and self.turbulence >= self.turbulence_threshold
        ):
            return 0.0

        price = float(self.state[index + 1])
        cash = float(self.state[0])
        if (
            price <= 0.0
            or not np.isfinite(price)
            or cash <= 0.0
            or not np.isfinite(cash)
        ):
            return 0.0

        unit_cost = price * (1.0 + float(self.buy_cost_pct[index]))
        if unit_cost <= 0.0 or not np.isfinite(unit_cost):
            return 0.0

        req_shares = int(action)
        ratio = cash / unit_cost
        if not np.isfinite(ratio) or ratio >= req_shares:
            buy_num_shares = req_shares
        else:
            buy_num_shares = int(ratio)
        while buy_num_shares > 0 and buy_num_shares * unit_cost > cash:
            buy_num_shares -= 1

        if buy_num_shares <= 0:
            return 0.0

        buy_amount = price * buy_num_shares * (1.0 + float(self.buy_cost_pct[index]))
        self.state[0] = max(0.0, cash - buy_amount)
        self.state[index + self.stock_dim + 1] += buy_num_shares
        self.cost += price * buy_num_shares * float(self.buy_cost_pct[index])
        self.trades += 1
        self.trade_days.add(self._get_date())
        return float(buy_num_shares)

    def _make_plot(self):
        plt.plot(self.asset_memory, "r")
        plt.savefig(f"results/account_value_trade_{self.episode}.png")
        plt.close()

    def _current_sharpe(self) -> float:
        self._sync_incremental_stats()
        if self._ret_n > 1 and self._ret_m2 > 0.0:
            std = np.sqrt(self._ret_m2 / self._ret_n)
            if std > 0.0:
                return float(np.sqrt(252.0) * self._ret_mean / std)
        return 0.0

    def _get_reward(self) -> float:
        """
        Custom reward combining Sharpe Ratio, Profit Factor,
        and a bonus/penalty based on trade activity.

        Mathematical Representation
        Reward = Sharpe-Ratio + Profit-Factor + Min-Trades-Penalty

        Sharpe Ratio = (sqroot(252) * r_mean / sigma_r)
        Profit Factor = sum(profits) / abs(sum(losses))
        Min-Trades-Penalty = 0 if unique_trades / step_count >= min_trade_factor else -1
        """
        self._sync_incremental_stats()

        if self._ret_n > 1 and self._ret_m2 > 0.0:
            std = np.sqrt(self._ret_m2 / self._ret_n)
            sharpe = float(np.sqrt(252.0) * self._ret_mean / std) if std > 0.0 else 0.0
        else:
            sharpe = 0.0

        if self._has_loss:
            profit_factor = (
                self._total_profit / abs(self._total_loss)
                if self._total_loss != 0.0
                else 0.0
            )
        elif self._has_profit:
            profit_factor = float("inf")
        else:
            profit_factor = 0.0

        trade_ratio = (
            self.unique_trades / self.step_count if self.step_count > 0 else 0.0
        )
        activity_penalty = 0.0 if trade_ratio >= self.min_trade_factor else -1.0

        return sharpe + profit_factor + activity_penalty

    def step(self, actions) -> Tuple[np.ndarray, float, bool, bool, dict]:
        self.terminal = self._day_idx >= self._num_days - 1
        self.step_count += 1

        if self.terminal:
            if self.make_plots:
                self._make_plot()
            prices = self.state[1 : 1 + self.stock_dim]
            shares = self.state[1 + self.stock_dim : 1 + 2 * self.stock_dim]
            end_total_asset = self._portfolio_total_asset(
                float(self.state[0]), prices, shares
            )

            self.reward = self._get_reward()

            if self.print_verbosity > 0:
                sharpe = self._current_sharpe()
                print("\n=================================")
                print(f"day: {self.day}, episode: {self.episode}")
                print(f"begin_total_asset: {self.asset_memory[0]:0.2f}")
                print(f"end_total_asset: {end_total_asset:0.2f}")
                print(f"total_reward: {self.reward:0.2f}")
                print(f"total_cost: {self.cost:0.2f}")
                print(f"total_trades: {self.trades}")
                if sharpe != 0.0:
                    print(f"Sharpe: {sharpe:0.3f}")
                print("=================================\n")

            return self.state.copy(), self.reward, self.terminal, False, {}

        act_arr = np.asarray(actions)
        if not np.isfinite(act_arr).all():
            act_arr = np.where(np.isfinite(act_arr), act_arr, act_arr.dtype.type(0))
        act_shares = (act_arr * self.hmax).astype(np.int64)

        if self.turbulence_threshold is not None:
            if self.turbulence >= self.turbulence_threshold:
                act_shares = np.full(self.stock_dim, -self.hmax, dtype=np.int64)

        executed_actions = np.zeros(self.stock_dim, dtype=np.int64)
        traded_any = False

        # Work on a fresh copy so previous self.state references are never mutated
        work_state = self.state.copy()
        w_prices = work_state[1 : 1 + self.stock_dim]
        w_shares = work_state[1 + self.stock_dim : 1 + 2 * self.stock_dim]

        if (
            self.turbulence_threshold is not None
            and self.turbulence >= self.turbulence_threshold
        ):
            # Turbulence liquidation: sell all positive holdings with positive finite price
            valid_sell = (w_prices > 0.0) & np.isfinite(w_prices) & (w_shares > 0.0)
            if valid_sell.any():
                sell_shares = w_shares[valid_sell]
                sell_prices = w_prices[valid_sell]
                sell_rates = self.sell_cost_pct[valid_sell]
                proceeds = sell_prices * sell_shares * (1.0 - sell_rates)
                fees = sell_prices * sell_shares * sell_rates

                work_state[0] += float(proceeds.sum())
                w_shares[valid_sell] = 0.0
                self.cost += float(fees.sum())
                n_sold = int(valid_sell.sum())
                self.trades += n_sold
                self.trade_history.extend({"profit": 0.0} for _ in range(n_sold))
                self.trade_days.add(self._get_date())
                executed_actions[valid_sell] = -sell_shares.astype(np.int64)
                traded_any = True
        else:
            # Phase 1: vectorized sells first to free cash
            sell_mask = (
                (act_shares < 0)
                & (w_prices > 0.0)
                & np.isfinite(w_prices)
                & (w_shares > 0.0)
            )
            if sell_mask.any():
                req_sell = (-act_shares[sell_mask]).astype(np.float64)
                avail_sell = w_shares[sell_mask]
                sell_shares = np.minimum(req_sell, avail_sell)
                sell_prices = w_prices[sell_mask]
                sell_rates = self.sell_cost_pct[sell_mask]
                proceeds = sell_prices * sell_shares * (1.0 - sell_rates)
                fees = sell_prices * sell_shares * sell_rates

                work_state[0] += float(proceeds.sum())
                w_shares[sell_mask] -= sell_shares
                self.cost += float(fees.sum())
                n_sold = int(sell_mask.sum())
                self.trades += n_sold
                self.trade_history.extend({"profit": 0.0} for _ in range(n_sold))
                self.trade_days.add(self._get_date())
                executed_actions[sell_mask] = -sell_shares.astype(np.int64)
                traded_any = True

            # Phase 2: vectorized fee-aware buys with strict non-negative cash guarantee
            cash = float(work_state[0])
            buy_mask = (act_shares > 0) & (w_prices > 0.0) & np.isfinite(w_prices)
            if cash > 0.0 and buy_mask.any():
                cand_idx = np.flatnonzero(buy_mask)
                cand_prices = w_prices[cand_idx]
                unit_costs_all = cand_prices * (1.0 + self.buy_cost_pct[cand_idx])
                valid_u = (unit_costs_all > 0.0) & np.isfinite(unit_costs_all)
                if valid_u.any():
                    buy_indices_all = cand_idx[valid_u]
                    buy_prices = cand_prices[valid_u]
                    unit_costs = unit_costs_all[valid_u]
                    buy_rates = self.buy_cost_pct[buy_indices_all]
                    req_buy = act_shares[buy_indices_all]
                    max_aff = np.floor(cash / unit_costs)
                    affordable = np.where(
                        max_aff >= req_buy,
                        req_buy,
                        np.minimum(max_aff, float(2**53)).astype(np.int64),
                    )
                    buy_shares = np.minimum(affordable, req_buy)
                    buy_amounts = buy_prices * buy_shares * (1.0 + buy_rates)
                    total_buy = float(buy_amounts.sum())
                    if total_buy > cash:
                        # Allocate scarce cash in descending action-priority order
                        # (breaking ties by ascending stock index).
                        prio_order = np.argsort(
                            -act_arr[buy_indices_all], kind="stable"
                        )
                        for pos, k in enumerate(prio_order):
                            sh = int(buy_shares[k])
                            if sh <= 0:
                                continue
                            if cash <= 0.0:
                                buy_shares[prio_order[pos:]] = 0
                                break
                            u = float(unit_costs[k])
                            amt = sh * u
                            if amt > cash:
                                sh = int(cash // u)
                                while sh > 0 and sh * u > cash:
                                    sh -= 1
                                buy_shares[k] = sh
                                amt = sh * u
                            cash = max(0.0, cash - amt)
                        buy_amounts = buy_prices * buy_shares * (1.0 + buy_rates)
                        total_buy = float(buy_amounts.sum())
                    pos_b = buy_shares > 0
                    if pos_b.any():
                        work_state[0] = max(0.0, float(work_state[0]) - total_buy)
                        buy_indices = buy_indices_all[pos_b]
                        final_buy_sh = buy_shares[pos_b]
                        final_prices = buy_prices[pos_b]
                        w_shares[buy_indices] += final_buy_sh
                        self.cost += float(
                            (
                                final_prices
                                * final_buy_sh
                                * self.buy_cost_pct[buy_indices]
                            ).sum()
                        )
                        self.trades += int(pos_b.sum())
                        self.trade_days.add(self._get_date())
                        executed_actions[buy_indices] = final_buy_sh
                        traded_any = True

        if traded_any:
            self.unique_trades += 1

        self.actions_memory.append(executed_actions)

        # Advance timestep in O(1) and update work_state in-place
        self.day += 1
        self._day_idx = (
            min(self._day_idx + 1, self._num_days - 1) if self._num_days > 0 else 0
        )

        if self.turbulence_threshold is not None and self._turbulence_panel is not None:
            self.turbulence = float(self._turbulence_panel[self._day_idx])

        d = self._day_idx
        work_state[1 : 1 + self.stock_dim] = self._close_panel[d]
        if self.tech_indicator_list:
            work_state[1 + 2 * self.stock_dim : self._min_state_dim] = self._tech_panel[
                d
            ].ravel()
        self.state = work_state

        end_total_asset = self._portfolio_total_asset(
            float(work_state[0]), w_prices, w_shares
        )

        self.asset_memory.append(end_total_asset)
        self.date_memory.append(self._get_date())
        self.reward = self._get_reward()
        self.rewards_memory.append(self.reward)
        self.state_memory.append(work_state.copy())

        return work_state.copy(), self.reward, self.terminal, False, {}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._seed(seed)
        self.day = 0
        self._day_idx = 0
        self.state = self._initiate_state()

        self.asset_memory = [self._compute_initial_total_asset()]
        self.turbulence = 0.0
        self.reward = 0.0
        self.cost = 0.0
        self.trades = 0
        self.unique_trades = 0
        self.step_count = 0
        self.terminal = False
        self.rewards_memory = []
        self.actions_memory = []
        self.date_memory = [self._get_date()]
        self.episode += 1
        self.trade_history = []
        self.trade_days = set()
        self.state_memory = []
        self._reset_incremental_stats()
        return self.state.copy(), {}

    def render(self, mode="human", close=False):
        return self.state

    def _initiate_state(self) -> np.ndarray:
        buf = np.zeros(self._state_dim_alloc, dtype=np.float64)
        d = self._day_idx
        if self.initial:
            buf[0] = self.initial_amount
            buf[1 : 1 + self.stock_dim] = self._close_panel[d]
            buf[1 + self.stock_dim : 1 + 2 * self.stock_dim] = self.num_stock_shares
        else:
            buf[0] = self.previous_state[0]
            buf[1 : 1 + self.stock_dim] = self._close_panel[d]
            buf[1 + self.stock_dim : 1 + 2 * self.stock_dim] = self.previous_state[
                1 + self.stock_dim : 1 + 2 * self.stock_dim
            ]
        if self.tech_indicator_list:
            buf[1 + 2 * self.stock_dim : self._min_state_dim] = self._tech_panel[
                d
            ].ravel()
        return buf

    def _update_state(self) -> np.ndarray:
        buf = self.state.copy()
        d = self._day_idx
        buf[1 : 1 + self.stock_dim] = self._close_panel[d]
        if self.tech_indicator_list:
            buf[1 + 2 * self.stock_dim : self._min_state_dim] = self._tech_panel[
                d
            ].ravel()
        return buf

    def _get_date(self):
        return self._dates[self._day_idx]

    def save_state_memory(self) -> pd.DataFrame:
        if self._is_multi_tic:
            date_list = self.date_memory[:-1]
            df_date = pd.DataFrame(date_list)
            df_date.columns = ["date"]
            state_list = self.state_memory
            df_states = pd.DataFrame(state_list)
            df_states.index = df_date.date
        else:
            date_list = self.date_memory[:-1]
            state_list = self.state_memory
            df_states = pd.DataFrame({"date": date_list, "states": state_list})
        return df_states

    def save_asset_memory(self) -> pd.DataFrame:
        date_list = self.date_memory
        asset_list = self.asset_memory
        df_account_value = pd.DataFrame(
            {"date": date_list, "account_value": asset_list}
        )
        return df_account_value

    def save_action_memory(self) -> pd.DataFrame:
        if self._is_multi_tic:
            date_list = self.date_memory[:-1]
            df_date = pd.DataFrame(date_list)
            df_date.columns = ["date"]
            action_list = self.actions_memory
            df_actions = pd.DataFrame(action_list)
            df_actions.columns = self._tics
            df_actions.index = df_date.date
        else:
            date_list = self.date_memory[:-1]
            action_list = self.actions_memory
            df_actions = pd.DataFrame({"date": date_list, "actions": action_list})
        return df_actions

    def _seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def get_sb_env(self):
        from stable_baselines3.common.vec_env import DummyVecEnv

        e = DummyVecEnv([lambda: self])
        obs = e.reset()
        return e, obs
