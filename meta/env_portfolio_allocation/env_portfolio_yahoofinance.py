"""From FinRL https://github.com/AI4Finance-LLC/FinRL/tree/master/finrl/env"""

import gym
import matplotlib
import numpy as np
import pandas as pd
from gym import spaces
from gym.utils import seeding

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3.common.vec_env import DummyVecEnv
from pathlib import Path


class StockPortfolioEnv(gym.Env):
    """A single stock trading environment for OpenAI gym

    Attributes
    ----------
        df: DataFrame
            input data
        stock_dim : int
            number of unique stocks
        hmax : int
            maximum number of shares to trade
        initial_amount : int
            start money
        transaction_cost_pct: float
            transaction cost percentage per trade
        reward_scaling: float
            scaling factor for reward, good for training
        state_space: int
            the dimension of input features
        action_space: int
            equals stock dimension
        tech_indicator_list: list
            a list of technical indicator names
        turbulence_threshold: int
            a threshold to control risk aversion
        day: int
            an increment number to control date

    Methods
    -------
    _sell_stock()
        perform sell action based on the sign of the action
    _buy_stock()
        perform buy action based on the sign of the action
    step()
        at each step the agent will return actions, then
        we will calculate the reward, and return the next observation.
    reset()
        reset the environment
    render()
        use render to return other functions
    save_asset_memory()
        return account value at each time step
    save_action_memory()
        return actions/positions at each time step


    """

    metadata = {"render.modes": ["human"]}

    def __init__(
        self,
        df,
        stock_dim,
        hmax,
        initial_amount,
        transaction_cost_pct,
        reward_scaling,
        state_space,
        action_space,
        tech_indicator_list,
        turbulence_threshold=None,
        lookback=252,
        time_index=0,
        cwd="./",
    ):
        # super(StockEnv, self).__init__()
        # money = 10 , scope = 1
        self.time_index = time_index
        self.lookback = lookback
        self.df = df
        self.stock_dim = stock_dim
        self.hmax = hmax
        self.initial_amount = initial_amount
        self.transaction_cost_pct = transaction_cost_pct
        self.reward_scaling = reward_scaling
        self.state_space = state_space
        self.action_space = action_space
        self.tech_indicator_list = tech_indicator_list
        self.cwd = Path(cwd)
        self.results_file = self.cwd / "results" / "rl"
        self.results_file.mkdir(parents=True, exist_ok=True)

        self.df = df
        self._build_index()

        # action_space normalization and shape is self.stock_dim
        self.action_space = spaces.Box(low=0, high=1, shape=(self.action_space,))
        # Shape = (34, 30)
        # covariance matrix + technical indicators
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(
                self.state_space + len(self.tech_indicator_list),
                self.state_space,
            ),
        )

        # load data from pre-indexed panel
        day = self.sorted_times[self.time_index]
        self.state, self.info = self._get_state_and_info_from_index(self.time_index)
        self.reward = 0.0
        self.terminal = False
        self.turbulence_threshold = turbulence_threshold
        # initalize state: inital portfolio return + individual stock return + individual weights
        self.portfolio_value = self.initial_amount

        # memorize portfolio value each step
        self.asset_memory = [self.initial_amount]
        # memorize portfolio return each step
        self.portfolio_return_memory = [0]
        self.actions_memory = [[1 / self.stock_dim] * self.stock_dim]
        self.date_memory = [day]

    def _build_index(self):
        """Pre-indexes sorted timestamps, per-day covariance references,
        zero-copy technical indicator & close price views, and O(1) DataFrame
        slice offsets.

        Guarantees consistent canonical ticker ordering across days so
        close-to-close returns and action memory columns stay aligned even when
        the input DataFrame has interleaved or unsorted ticker rows.
        """
        time_vals = self.df["time"]
        converted_time = None
        if not pd.api.types.is_datetime64_any_dtype(time_vals):
            time_vals = pd.to_datetime(time_vals)
            converted_time = time_vals

        if time_vals.isna().any():
            raise ValueError(
                "Input dataframe contains missing values (NaT/NaN) in 'time' column."
            )

        time_codes, sorted_times = pd.factorize(time_vals, sort=True)
        self.sorted_times = sorted_times
        self._time_index = pd.Index(sorted_times)

        n_days = len(sorted_times)
        n_rows = len(self.df)
        if n_days == 0 or n_rows == 0:
            self._sorted_df = self.df.copy().reset_index(drop=True)
            self._time_offsets = np.zeros(n_days + 1, dtype=np.int64)
            self._is_uniform_tics = False
            self._day_covs = np.empty(0, dtype=object)
            self._tech_2d = np.empty(
                (0, len(self.tech_indicator_list)), dtype=np.float64
            )
            self._tech_3d = None
            self._close_matrix = np.empty((0, self.stock_dim), dtype=np.float64)
            return

        if self.df["tic"].isna().any():
            raise ValueError(
                "Input dataframe contains missing values (NaN/None) in 'tic' column."
            )

        tic_codes, tic_list = pd.factorize(self.df["tic"], sort=False)
        n_tics = len(tic_list)

        # Check if already time-sorted with equal per-day counts and consistent ticker order
        is_time_sorted = bool(np.all(time_codes[1:] >= time_codes[:-1]))
        canonical_tic_rank = np.empty(n_tics, dtype=np.int64)
        canonical_tic_rank[np.argsort(tic_list)] = np.arange(n_tics, dtype=np.int64)
        ranked_tics = canonical_tic_rank[tic_codes]

        already_aligned = False
        if is_time_sorted and n_tics > 0:
            counts = np.bincount(time_codes, minlength=n_days)
            if np.all(counts == n_tics):
                first_block = ranked_tics[:n_tics]
                already_aligned = bool(
                    np.array_equal(
                        ranked_tics.reshape(n_days, n_tics),
                        np.broadcast_to(first_block, (n_days, n_tics)),
                    )
                )

        if already_aligned:
            df_copy = self.df.copy(deep=True)
            if converted_time is not None:
                df_copy["time"] = converted_time
            self._sorted_df = df_copy.reset_index(drop=True)
            sorted_time_codes = time_codes
        else:
            df_copy = self.df.copy()
            if converted_time is not None:
                df_copy["time"] = converted_time
            order = np.lexsort((ranked_tics, time_codes))
            self._sorted_df = df_copy.iloc[order].reset_index(drop=True)
            sorted_time_codes = time_codes[order]

        counts = np.bincount(sorted_time_codes, minlength=n_days)
        self._time_offsets = np.empty(n_days + 1, dtype=np.int64)
        self._time_offsets[0] = 0
        np.cumsum(counts, out=self._time_offsets[1:])

        raw_day_covs = self._sorted_df["cov_list"].to_numpy()[self._time_offsets[:-1]]
        first_cov = np.asarray(raw_day_covs[0], dtype=np.float64)
        cov_dim = first_cov.shape[0]
        self._is_uniform_tics = bool(np.all(counts == cov_dim))

        if not already_aligned:
            time_order = (
                None if is_time_sorted else np.argsort(time_codes, kind="mergesort")
            )
            day_cov_list = list(raw_day_covs)
            for d in range(n_days):
                lo = self._time_offsets[d]
                hi = self._time_offsets[d + 1]
                day_ranks = (
                    ranked_tics[lo:hi]
                    if is_time_sorted
                    else ranked_tics[time_order[lo:hi]]
                )
                m = len(day_ranks)
                if m > 1 and not np.all(day_ranks[1:] >= day_ranks[:-1]):
                    cov_mat = np.asarray(day_cov_list[d], dtype=np.float64)
                    if cov_mat.ndim == 2 and cov_mat.shape == (m, m):
                        perm = np.argsort(day_ranks, kind="mergesort")
                        day_cov_list[d] = cov_mat[np.ix_(perm, perm)]
            self._day_covs = np.empty(n_days, dtype=object)
            self._day_covs[:] = day_cov_list
        else:
            self._day_covs = raw_day_covs

        # Contiguous read-only tech/close views decoupled from caller's DataFrame
        tech_vals = self._sorted_df[self.tech_indicator_list].to_numpy(
            dtype=np.float64, copy=True
        )
        tech_vals.flags.writeable = False
        self._tech_2d = tech_vals
        if self._is_uniform_tics:
            self._tech_3d = tech_vals.reshape(
                n_days, cov_dim, len(self.tech_indicator_list)
            )
            self._close_matrix = (
                self._sorted_df["close"]
                .to_numpy(dtype=np.float64, copy=True)
                .reshape(n_days, cov_dim)
            )
            self._close_matrix.flags.writeable = False
        else:
            self._tech_3d = None
            self._close_matrix = None

    def step(self, actions):
        self.terminal = self.time_index >= len(self.sorted_times) - 1

        if self.terminal:
            df = pd.DataFrame(
                {"date": self.date_memory, "daily_return": self.portfolio_return_memory}
            )
            df.set_index("date", inplace=True)
            plt.plot((1 + df.daily_return).cumprod() * self.initial_amount, "r")
            plt.savefig(self.results_file / "cumulative_reward.png")
            plt.close()

            plt.plot(self.portfolio_return_memory, "r")
            plt.savefig(self.results_file / "rewards.png")
            plt.close()

            print("=================================")
            print(f"begin_total_asset:{self.asset_memory[0]}")
            print(f"end_total_asset:{self.portfolio_value}")

            df_daily_return = pd.DataFrame(self.portfolio_return_memory)
            df_daily_return.columns = ["daily_return"]
            if df_daily_return["daily_return"].std() != 0:
                sharpe = (
                    (252**0.5)
                    * df_daily_return["daily_return"].mean()
                    / df_daily_return["daily_return"].std()
                )
                print("Sharpe: ", sharpe)
            print("=================================")
            return self.state, self.reward, self.terminal, False, self.info

        else:
            # actions are the portfolio weight; normalize to sum of 1
            actions = np.asarray(actions, dtype=np.float64)
            if np.isclose(np.sum(actions), 1.0, atol=1e-6) and np.min(actions) >= 0:
                weights = actions
            else:
                weights = self.softmax_normalization(actions)
            self.actions_memory.append(weights)

            # load next state from pre-indexed panel
            self.time_index += 1
            day = self.sorted_times[self.time_index]
            self.state, self.info = self._get_state_and_info_from_index(self.time_index)

            # calculate portfolio return using ticker-aligned contiguous close prices
            if self._close_matrix is not None:
                curr_close = self._close_matrix[self.time_index]
                prev_close = self._close_matrix[self.time_index - 1]
            else:
                curr_close = self.data.close.to_numpy(dtype=np.float64, copy=False)
                prev_close = (
                    self._sorted_df["close"]
                    .iloc[
                        self._time_offsets[self.time_index - 1] : self._time_offsets[
                            self.time_index
                        ]
                    ]
                    .to_numpy(dtype=np.float64, copy=False)
                )
            portfolio_return = float(np.dot((curr_close / prev_close) - 1.0, weights))
            # update portfolio value
            new_portfolio_value = self.portfolio_value * (1 + portfolio_return)
            self.portfolio_value = new_portfolio_value

            # save into memory
            self.portfolio_return_memory.append(portfolio_return)
            self.date_memory.append(day)
            self.asset_memory.append(new_portfolio_value)

            # the reward is the new portfolio value or end portfolo value
            self.reward = new_portfolio_value

        return self.state, self.reward, self.terminal, False, self.info

    def reset(self):
        self.time_index = 0
        self.asset_memory = [self.initial_amount]
        day = self.sorted_times[self.time_index]
        self.state, self.info = self._get_state_and_info_from_index(self.time_index)
        self.portfolio_value = self.initial_amount
        self.reward = 0.0
        self.terminal = False
        self.portfolio_return_memory = [0]
        self.actions_memory = [[1 / self.stock_dim] * self.stock_dim]
        self.date_memory = [day]
        return self.state, self.info

    def _get_state_and_info_from_index(self, day_idx):
        lo = self._time_offsets[day_idx]
        hi = self._time_offsets[day_idx + 1]
        self.data = self._sorted_df.iloc[lo:hi]
        if self._is_uniform_tics:
            state = np.vstack((self._day_covs[day_idx], self._tech_3d[day_idx].T))
        else:
            tech_slice = self._tech_2d[lo:hi].T
            state = np.vstack((self._day_covs[day_idx], tech_slice))
        info = {
            "data": self._sorted_df.iloc[:hi],
        }
        return state, info

    def get_state_and_info_from_day(self, day):
        if isinstance(day, (int, np.integer)):
            day_idx = int(day)
            if day_idx < 0:
                day_idx += len(self.sorted_times)
            if day_idx < 0 or day_idx >= len(self.sorted_times):
                raise IndexError(
                    "Day index {} out of range for {} trading days.".format(
                        day, len(self.sorted_times)
                    )
                )
        else:
            day_idx = self._time_index.get_loc(day)
        return self._get_state_and_info_from_index(day_idx)

    def render(self, mode="human"):
        return self.state

    def softmax_normalization(self, actions):
        actions = np.asarray(actions)
        shifted = actions - np.max(actions)
        numerator = np.exp(shifted)
        denominator = np.sum(numerator)
        softmax_output = numerator / denominator
        return softmax_output

    def save_asset_memory(self):
        date_list = self.date_memory
        portfolio_return = self.portfolio_return_memory
        # print(len(date_list))
        # print(len(asset_list))
        df_account_value = pd.DataFrame(
            {"date": date_list, "daily_return": portfolio_return}
        )
        return df_account_value

    def save_action_memory(self):
        # date and close price length must match actions length
        date_list = self.date_memory
        df_date = pd.DataFrame(date_list)
        df_date.columns = ["date"]

        action_list = self.actions_memory
        df_actions = pd.DataFrame(action_list)
        df_actions.columns = self.data.tic.values
        df_actions.index = df_date.date
        # df_actions = pd.DataFrame({'date':date_list,'actions':action_list})
        return df_actions

    def _seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def get_sb_env(self):
        e = DummyVecEnv([lambda: self])
        obs = e.reset()
        return e, obs
