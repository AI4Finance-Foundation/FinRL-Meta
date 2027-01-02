"""From FinRL https://github.com/AI4Finance-LLC/FinRL/tree/master/finrl/env"""

import math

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

try:
    import quantstats as qs
except ModuleNotFoundError:
    raise ModuleNotFoundError(
        """QuantStats module not found, environment can't plot results and calculate indicadors.
        This module is not installed with FinRL. Install by running one of the options:
        pip install quantstats --upgrade --no-cache-dir
        conda install -c ranaroussi quantstats
        """
    )


class PortfolioOptimizationEnv(gym.Env):
    """A portfolio allocantion environment for OpenAI gym.

    This environment simulates the interactions between an agent and the financial market
    based on data provided by a dataframe. The dataframe contains the time series of
    features defined by the user (such as closing, high and low prices) and must have
    a time and a tic column with a list of datetimes and ticker symbols respectively.
    An example of dataframe is shown below::

            date        high            low             close           tic
        0   2020-12-23  0.157414        0.127420        0.136394        ADA-USD
        1   2020-12-23  34.381519       30.074295       31.097898       BNB-USD
        2   2020-12-23  24024.490234    22802.646484    23241.345703    BTC-USD
        3   2020-12-23  0.004735        0.003640        0.003768        DOGE-USD
        4   2020-12-23  637.122803      560.364258      583.714600      ETH-USD
        ... ...         ...             ...             ...             ...

    Based on this dataframe, the environment will create an observation space that can
    be a Dict or a Box. The Box observation space is a three-dimensional array of shape
    (f, n, t), where f is the number of features, n is the number of stocks in the
    portfolio and t is the user-defined time window. If the environment is created with
    the parameter return_last_action set to True, the observation space is a Dict with
    the following keys::

        {
        "state": three-dimensional Box (f, n, t) representing the time series,
        "last_action": one-dimensional Box (n+1,) representing the portfolio weights
        }

    Note that the action space of this environment is an one-dimensional Box with size
    n + 1 because the portfolio weights must contains the weights related to all the
    stocks in the portfolio and to the remaining cash.

    Attributes:
        action_space: Action space.
        observation_space: Observation space.
        episode_length: Number of timesteps of an episode.
    """

    metadata = {"render.modes": ["human"]}

    def __init__(
        self,
        df,
        initial_amount,
        order_df=True,
        return_last_action=False,
        normalize_df="by_previous_time",
        reward_scaling=1,
        comission_fee_model="trf",
        comission_fee_pct=0,
        features=["close", "high", "low"],
        valuation_feature="close",
        time_column="date",
        time_format="%Y-%m-%d",
        tic_column="tic",
        time_window=1,
        cwd="./",
        new_gym_api=False,
    ):
        """Initializes environment's instance.

        Args:
            df: Dataframe with market information over a period of time.
            initial_amount: Initial amount of cash available to be invested.
            order_df: If True input dataframe is ordered by time.
            return_last_action: If True, observations also return the last performed
                action. Note that, in that case, the observation space is a Dict.
            normalize_df: Defines the normalization method applied to input dataframe.
                Possible values are "by_previous_time", "by_fist_time_window_value",
                "by_COLUMN_NAME" (where COLUMN_NAME must be changed to a real column
                name) and a custom function. If None no normalization is done.
            reward_scaling: A scaling factor to multiply the reward function. This
                factor can help training.
            comission_fee_model: Model used to simulate comission fee. Possible values
                are "trf" (for transaction remainder factor model) and "wvm" (for weights
                vector modifier model). If None, commission fees are not considered.
            comission_fee_pct: Percentage to be used in comission fee. It must be a value
                between 0 and 1.
            features: List of features to be considered in the observation space. The
                items
                of the list must be names of columns of the input dataframe.
            valuation_feature: Feature to be considered in the portfolio value calculation.
            time_column: Name of the dataframe's column that contain the datetimes that
                index the dataframe.
            time_format: Formatting string of time column.
            tic_name: Name of the dataframe's column that contain ticker symbols.
            time_window: Size of time window.
            cwd: Local repository in which resulting graphs will be saved.
            new_gym_api: If True, the environment will use the new gym api standard for
                step and reset methods.
        """
        # super(StockEnv, self).__init__()
        # money = 10 , scope = 1
        self._time_window = time_window
        self._time_index = time_window - 1
        self._time_column = time_column
        self._time_format = time_format
        self._tic_column = tic_column
        self._df = df
        self._initial_amount = initial_amount
        self._return_last_action = return_last_action
        self._reward_scaling = reward_scaling
        self._comission_fee_pct = comission_fee_pct
        self._comission_fee_model = comission_fee_model
        self._features = features
        self._valuation_feature = valuation_feature
        self._cwd = Path(cwd)
        self._new_gym_api = new_gym_api

        # results file
        self._results_file = self._cwd / "results" / "rl"
        self._results_file.mkdir(parents=True, exist_ok=True)

        # price variation
        self._df_price_variation = None

        # preprocess data
        self._preprocess_data(order_df, normalize_df)

        # pre-index sorted times, tickers, contiguous 3D NumPy panel, and price variations
        self._build_panel_index()
        self._stock_dim = len(self._tic_list)
        action_space = 1 + self._stock_dim

        # define episode length
        self.episode_length = len(self._sorted_times) - time_window + 1

        # define action space
        self.action_space = spaces.Box(low=0, high=1, shape=(action_space,))

        # define observation state
        if self._return_last_action:
            # if  last action must be returned, a dict observation
            # is defined
            self.observation_space = spaces.Dict(
                {
                    "state": spaces.Box(
                        low=-np.inf,
                        high=np.inf,
                        shape=(len(self._features), self._stock_dim, self._time_window),
                    ),
                    "last_action": spaces.Box(low=0, high=1, shape=(action_space,)),
                }
            )
        else:
            # if information about last action is not relevant,
            # a 3D observation space is defined
            self.observation_space = spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(len(self._features), self._stock_dim, self._time_window),
            )

        self._reset_memory()

        self._portfolio_value = self._initial_amount
        self._reward = 0.0
        self._terminal = False

    def step(self, actions):
        """Performs a simulation step.

        Args:
            actions: An unidimensional array containing the new portfolio
                weights.

        Note:
            If the environment was created with "return_last_action" set to
            True, the next state returned will be a Dict. If it's set to False,
            the next state will be a Box. You can check the observation state
            through the attribute "observation_space".

        Returns:
            If "new_gym_api" is set to True, the following tuple is returned:
            (state, reward, terminal, truncated, info). If it's set to False,
            the following tuple is returned: (state, reward, terminal, info).

            state: Next simulation state.
            reward: Reward related to the last performed action.
            terminal: If True, the environment is in a terminal state.
            truncated: If True, the environment has passed it's simulation
                time limit. Currently, it's always False.
            info: A dictionary containing informations about the last state.
        """
        self._terminal = self._time_index >= len(self._sorted_times) - 1

        if self._terminal:
            metrics_df = pd.DataFrame(
                {
                    "date": self._date_memory,
                    "returns": self._portfolio_return_memory,
                    "rewards": self._portfolio_reward_memory,
                    "portfolio_values": self._asset_memory["final"],
                }
            )
            metrics_df.set_index("date", inplace=True)

            plt.plot(metrics_df["portfolio_values"], "r")
            plt.title("Portfolio Value Over Time")
            plt.xlabel("Time")
            plt.ylabel("Portfolio value")
            plt.savefig(self._results_file / "portfolio_value.png")
            plt.close()

            plt.plot(self._portfolio_reward_memory, "r")
            plt.title("Reward Over Time")
            plt.xlabel("Time")
            plt.ylabel("Reward")
            plt.savefig(self._results_file / "reward.png")
            plt.close()

            plt.plot(self._actions_memory)
            plt.title("Actions performed")
            plt.xlabel("Time")
            plt.ylabel("Weight")
            plt.savefig(self._results_file / "actions.png")
            plt.close()

            print("=================================")
            print("Initial portfolio value:{}".format(self._asset_memory["final"][0]))
            print("Final portfolio value: {}".format(self._portfolio_value))
            print(
                "Final accumulative portfolio value: {}".format(
                    self._portfolio_value / self._asset_memory["final"][0]
                )
            )
            print(
                "Maximum DrawDown: {}".format(
                    qs.stats.max_drawdown(metrics_df["portfolio_values"])
                )
            )
            print("Sharpe ratio: {}".format(qs.stats.sharpe(metrics_df["returns"])))
            print("=================================")

            qs.plots.snapshot(
                metrics_df["returns"],
                show=False,
                savefig=self._results_file / "portfolio_summary.png",
            )

            if self._new_gym_api:
                return self._state, self._reward, self._terminal, False, self._info
            return self._state, self._reward, self._terminal, self._info

        else:
            # transform action to numpy array (if it's a list)
            actions = np.array(actions, dtype=np.float32)

            # if necessary, normalize weights
            if math.isclose(np.sum(actions), 1, abs_tol=1e-6) and np.min(actions) >= 0:
                weights = actions
            else:
                weights = self._softmax_normalization(actions)

            # save initial portfolio weights for this time step
            self._actions_memory.append(weights)

            # get last step final weights and portfolio_value
            last_weights = self._final_weights[-1]

            # load next state
            self._time_index += 1
            self._state, self._info = self._get_state_and_info_from_time_index(
                self._time_index
            )

            # if using weights vector modifier, we need to modify weights vector
            if self._comission_fee_model == "wvm":
                delta_weights = weights - last_weights
                delta_assets = delta_weights[1:]  # disconsider
                # calculate fees considering weights modification
                fees = np.sum(np.abs(delta_assets * self._portfolio_value))
                if fees > weights[0] * self._portfolio_value:
                    weights = last_weights
                    # maybe add negative reward
                else:
                    portfolio = weights * self._portfolio_value
                    portfolio[0] -= fees
                    self._portfolio_value = np.sum(portfolio)  # new portfolio value
                    weights = portfolio / self._portfolio_value  # new weights
            elif self._comission_fee_model == "trf":
                last_mu = 1
                mu = 1 - 2 * self._comission_fee_pct + self._comission_fee_pct**2
                while abs(mu - last_mu) > 1e-10:
                    last_mu = mu
                    mu = (
                        1
                        - self._comission_fee_pct * weights[0]
                        - (2 * self._comission_fee_pct - self._comission_fee_pct**2)
                        * np.sum(np.maximum(last_weights[1:] - mu * weights[1:], 0))
                    ) / (1 - self._comission_fee_pct * weights[0])
                self._portfolio_value = mu * self._portfolio_value

            # save initial portfolio value of this time step
            self._asset_memory["initial"].append(self._portfolio_value)

            # time passes and time variation changes the portfolio distribution
            portfolio = self._portfolio_value * (weights * self._price_variation)

            # calculate new portfolio value and weights
            self._portfolio_value = np.sum(portfolio)
            weights = portfolio / self._portfolio_value

            # save final portfolio value and weights of this time step
            self._asset_memory["final"].append(self._portfolio_value)
            self._final_weights.append(weights)

            # save date memory
            self._date_memory.append(self._info["end_time"])

            # define portfolio return
            rate_of_return = (
                self._asset_memory["final"][-1] / self._asset_memory["final"][-2]
            )
            portfolio_return = rate_of_return - 1
            portfolio_reward = np.log(rate_of_return)

            # save portfolio return memory
            self._portfolio_return_memory.append(portfolio_return)
            self._portfolio_reward_memory.append(portfolio_reward)

            # Define portfolio return
            self._reward = portfolio_reward
            self._reward = self._reward * self._reward_scaling

        if self._new_gym_api:
            return self._state, self._reward, self._terminal, False, self._info
        return self._state, self._reward, self._terminal, self._info

    def reset(self):
        """Resets the environment and returns it to its initial state (the
        fist date of the dataframe).

        Note:
            If the environment was created with "return_last_action" set to
            True, the initial state will be a Dict. If it's set to False,
            the initial state will be a Box. You can check the observation
            state through the attribute "observation_space".

        Returns:
            If "new_gym_api" is set to True, the following tuple is returned:
            (state, info). If it's set to False, only the initial state is
            returned.

            state: Initial state.
            info: Initial state info.
        """
        # time_index must start a little bit in the future to implement lookback
        self._time_index = self._time_window - 1
        self._reset_memory()

        self._state, self._info = self._get_state_and_info_from_time_index(
            self._time_index
        )
        self._portfolio_value = self._initial_amount
        self._reward = 0.0
        self._terminal = False

        if self._new_gym_api:
            return self._state, self._info
        return self._state

    def _build_panel_index(self):
        """Builds pre-indexed contiguous NumPy panels and O(1) time-slice offsets.

        For rectangular (T x N) panels, stores a C-contiguous (T, F, N) float32
        array and a (T, N + 1) float32 price-variation matrix so each simulation
        step slices state and price variations in O(N * W * F) without scanning
        the full DataFrame or performing quadratic np.append copies. Falls back
        to per-ticker binary-searchable arrays for irregular panels with missing
        or duplicate (time, tic) entries.
        """
        time_col = self._time_column
        tic_col = self._tic_column
        features = self._features
        n_feats = len(features)

        if self._df[time_col].isna().any():
            raise ValueError(
                "Input dataframe contains missing values (NaT/NaN) in time column '{}'.".format(
                    time_col
                )
            )
        if self._df[tic_col].isna().any():
            raise ValueError(
                "Input dataframe contains missing values (NaN/None) in ticker column '{}'.".format(
                    tic_col
                )
            )

        time_codes, sorted_times = pd.factorize(self._df[time_col], sort=True)
        tic_codes, tic_list = pd.factorize(self._df[tic_col], sort=False)
        self._sorted_times = sorted_times
        self._tic_list = tic_list

        n_times = len(sorted_times)
        n_tics = len(tic_list)
        n_rows = len(self._df)

        # Build O(1) time-sorted DataFrame slice table for info["data"] / self._data
        if n_rows == 0 or n_times == 0:
            self._time_df = self._df[[time_col, tic_col] + features].reset_index(
                drop=True
            )
            self._time_offsets = np.zeros(n_times + 1, dtype=np.int64)
        elif np.all(time_codes[1:] >= time_codes[:-1]):
            counts = np.bincount(time_codes, minlength=n_times)
            self._time_offsets = np.empty(n_times + 1, dtype=np.int64)
            self._time_offsets[0] = 0
            np.cumsum(counts, out=self._time_offsets[1:])
            self._time_df = self._df[[time_col, tic_col] + features].reset_index(
                drop=True
            )
        else:
            time_order = np.argsort(time_codes, kind="mergesort")
            counts = np.bincount(time_codes, minlength=n_times)
            self._time_offsets = np.empty(n_times + 1, dtype=np.int64)
            self._time_offsets[0] = 0
            np.cumsum(counts, out=self._time_offsets[1:])
            self._time_df = self._df.iloc[time_order][
                [time_col, tic_col] + features
            ].reset_index(drop=True)

        # Detect unique rectangular (T x N) layout
        is_rectangular = False
        if n_times > 0 and n_tics > 0 and n_rows == n_times * n_tics:
            expected_t = np.repeat(np.arange(n_times, dtype=np.intp), n_tics)
            expected_n = np.tile(np.arange(n_tics, dtype=np.intp), n_times)
            if np.array_equal(time_codes, expected_t) and np.array_equal(
                tic_codes, expected_n
            ):
                is_rectangular = True
            else:
                flat_keys = time_codes.astype(np.int64) * n_tics + tic_codes.astype(
                    np.int64
                )
                sorted_keys = np.sort(flat_keys)
                is_rectangular = bool(np.all(sorted_keys[1:] != sorted_keys[:-1]))

        self._is_rectangular = is_rectangular

        pv_df = self._df_price_variation
        if pv_df[time_col].isna().any():
            raise ValueError(
                "Price variation dataframe contains missing values (NaT/NaN) in time column '{}'.".format(
                    time_col
                )
            )
        if pv_df[tic_col].isna().any():
            raise ValueError(
                "Price variation dataframe contains missing values (NaN/None) in ticker column '{}'.".format(
                    tic_col
                )
            )
        pv_vals = pv_df[self._valuation_feature].to_numpy(dtype=np.float32, copy=False)
        same_layout_as_pv = (
            len(pv_df) == n_rows
            and np.array_equal(
                pv_df[time_col].to_numpy(), self._df[time_col].to_numpy()
            )
            and np.array_equal(pv_df[tic_col].to_numpy(), self._df[tic_col].to_numpy())
        )
        if same_layout_as_pv:
            pv_time_codes = time_codes
            pv_tic_codes = tic_codes
        else:
            pv_time_index = pd.Index(sorted_times)
            pv_tic_index = pd.Index(tic_list)
            pv_time_codes = pv_time_index.get_indexer(pv_df[time_col])
            pv_tic_codes = pv_tic_index.get_indexer(pv_df[tic_col])

        if is_rectangular:
            feature_vals = self._df[features].to_numpy(dtype=np.float32, copy=False)
            panel_tfn = np.empty((n_times, n_feats, n_tics), dtype=np.float32)
            panel_tfn[time_codes, :, tic_codes] = feature_vals
            panel_tfn.flags.writeable = False
            self._panel_tfn = panel_tfn

            pv_matrix = np.ones((n_times, n_tics + 1), dtype=np.float32)
            valid_pv = (pv_time_codes >= 0) & (pv_tic_codes >= 0)
            if (
                same_layout_as_pv
                and np.array_equal(
                    time_codes, np.repeat(np.arange(n_times, dtype=np.intp), n_tics)
                )
                and np.array_equal(
                    tic_codes, np.tile(np.arange(n_tics, dtype=np.intp), n_times)
                )
            ):
                pv_matrix[:, 1:] = pv_vals.reshape(n_times, n_tics)
            else:
                vt = pv_time_codes[valid_pv]
                vn = pv_tic_codes[valid_pv]
                vv = pv_vals[valid_pv]
                if len(vt) > 1:
                    flat_pv_keys = vt.astype(np.int64) * n_tics + vn.astype(np.int64)
                    sorted_pv_keys = np.sort(flat_pv_keys)
                    if np.any(sorted_pv_keys[1:] == sorted_pv_keys[:-1]):
                        _, first_idx = np.unique(flat_pv_keys, return_index=True)
                        vt = vt[first_idx]
                        vn = vn[first_idx]
                        vv = vv[first_idx]
                pv_matrix[vt, 1 + vn] = vv
            pv_matrix.flags.writeable = False
            self._price_variation_matrix = pv_matrix
        else:
            self._panel_tfn = None
            self._price_variation_matrix = None

            feature_vals = self._df[features].to_numpy(dtype=np.float32, copy=False)
            tic_order = np.argsort(tic_codes, kind="mergesort")
            sorted_tics = tic_codes[tic_order]
            tic_counts = np.bincount(sorted_tics, minlength=n_tics)
            tic_starts = np.empty(n_tics + 1, dtype=np.int64)
            tic_starts[0] = 0
            np.cumsum(tic_counts, out=tic_starts[1:])

            ragged_times = []
            ragged_features = []
            for tic_idx in range(n_tics):
                grp_rows = tic_order[tic_starts[tic_idx] : tic_starts[tic_idx + 1]]
                grp_times = time_codes[grp_rows]
                sub_order = np.argsort(grp_times, kind="mergesort")
                rt = grp_times[sub_order]
                rf = feature_vals[grp_rows[sub_order]]
                rt.flags.writeable = False
                rf.flags.writeable = False
                ragged_times.append(rt)
                ragged_features.append(rf)
            self._ragged_times = ragged_times
            self._ragged_features = ragged_features

            valid_pv = (pv_time_codes >= 0) & (pv_tic_codes >= 0)
            pv_by_time = {}
            for t_idx, val in zip(pv_time_codes[valid_pv], pv_vals[valid_pv]):
                t_int = int(t_idx)
                if t_int not in pv_by_time:
                    pv_by_time[t_int] = [val]
                else:
                    pv_by_time[t_int].append(val)
            self._pv_by_time_idx = []
            for t_idx in range(n_times):
                pv_arr = np.array([1.0] + pv_by_time.get(t_idx, []), dtype=np.float32)
                pv_arr.flags.writeable = False
                self._pv_by_time_idx.append(pv_arr)

    def _get_state_and_info_from_time_index(self, time_index):
        """Gets state and information given a time index. It also updates "data"
        attribute with information about the current simulation step.

        Args:
            time_index: An integer that represents the index of a specific datetime.
                The initial datetime of the dataframe is given by 0.

        Note:
            If the environment was created with "return_last_action" set to
            True, the returned state will be a Dict. If it's set to False,
            the returned state will be a Box. You can check the observation
            state through the attribute "observation_space".

        Returns:
            A tuple with the following form: (state, info).

            state: The state of the current time index. It can be a Box or a Dict.
            info: A dictionary with some informations about the current simulation
                step. The dict has the following keys::

                {
                "tics": List of ticker symbols,
                "start_time": Start time of current time window,
                "start_time_index": Index of start time of current time window,
                "end_time": End time of current time window,
                "end_time_index": Index of end time of current time window,
                "data": Data related to the current time window,
                "price_variation": Price variation of current time step
                }
        """
        # returns state in form (channels, tics, timesteps)
        start_index = time_index - (self._time_window - 1)
        end_time = self._sorted_times[time_index]
        start_time = self._sorted_times[start_index]

        # O(1) contiguous slice for time window data
        self._data = self._time_df.iloc[
            self._time_offsets[start_index] : self._time_offsets[time_index + 1]
        ]

        if self._is_rectangular:
            # O(1) price variation slice and O(F * N * W) contiguous panel copy
            self._price_variation = self._price_variation_matrix[time_index].copy()
            state = np.array(
                self._panel_tfn[start_index : time_index + 1].transpose(1, 2, 0),
                order="C",
                copy=True,
            )
        else:
            self._price_variation = self._pv_by_time_idx[time_index].copy()
            end_exclusive = time_index + 1
            tic_slices = []
            for tic_times, tic_features in zip(
                self._ragged_times, self._ragged_features
            ):
                lo = int(np.searchsorted(tic_times, start_index, side="left"))
                hi = int(np.searchsorted(tic_times, end_exclusive, side="left"))
                tic_slices.append(tic_features[lo:hi].T)
            state = np.stack(tic_slices, axis=1)

        info = {
            "tics": self._tic_list,
            "start_time": start_time,
            "start_time_index": start_index,
            "end_time": end_time,
            "end_time_index": time_index,
            "data": self._data,
            "price_variation": self._price_variation,
        }
        return self._standardize_state(state), info

    def render(self, mode="human"):
        """Renders the environment.

        Returns:
            Observation of current simulation step.
        """
        return self._state

    def _softmax_normalization(self, actions):
        """Normalizes the action vector using numerically stable softmax function.

        Returns:
            Normalized action vector (portfolio vector).
        """
        actions = np.asarray(actions)
        shifted = actions - np.max(actions)
        numerator = np.exp(shifted)
        denominator = np.sum(numerator)
        softmax_output = numerator / denominator
        return softmax_output

    def enumerate_portfolio(self):
        """Enumerates the current porfolio by showing the ticker symbols
        of all the investments considered in the portfolio.
        """
        print("Index: 0. Tic: Cash")
        for index, tic in enumerate(self._tic_list):
            print("Index: {}. Tic: {}".format(index + 1, tic))

    def _preprocess_data(self, order, normalize):
        """Orders and normalizes the environment's dataframe.

        Args:
            order: If true, the dataframe will be ordered by ticker list
                and datetime.
            normalize: Defines the normalization method applied to the dataframe.
                Possible values are "by_previous_time", "by_fist_time_window_value",
                "by_COLUMN_NAME" (where COLUMN_NAME must be changed to a real column
                name) and a custom function. If None no normalization is done.
        """
        # order time dataframe by tic and time without mutating caller's dataframe
        if order:
            self._df = self._df.sort_values(by=[self._tic_column, self._time_column])
        else:
            self._df = self._df.copy()
        # defining price variation after ordering dataframe
        self._df_price_variation = self._temporal_variation_df()
        # apply normalization
        if normalize == "by_previous_time":
            print("Normalizing {} by previous time...".format(self._features))
            self._df_price_variation[self._time_column] = pd.to_datetime(
                self._df_price_variation[self._time_column]
            )
            self._df_price_variation[self._features] = self._df_price_variation[
                self._features
            ].astype("float32")
            if (
                self._valuation_feature in self._df_price_variation.columns
                and self._valuation_feature not in self._features
            ):
                self._df_price_variation[self._valuation_feature] = (
                    self._df_price_variation[self._valuation_feature].astype("float32")
                )
            self._df = self._df_price_variation.copy()
        else:
            if normalize:
                self._normalize_dataframe(normalize)
            # transform str to datetime
            self._df[self._time_column] = pd.to_datetime(self._df[self._time_column])
            self._df_price_variation[self._time_column] = pd.to_datetime(
                self._df_price_variation[self._time_column]
            )
            # transform numeric variables to float32 (compatibility with pytorch)
            self._df[self._features] = self._df[self._features].astype("float32")
            self._df_price_variation[self._features] = self._df_price_variation[
                self._features
            ].astype("float32")
            if (
                self._valuation_feature in self._df_price_variation.columns
                and self._valuation_feature not in self._features
            ):
                self._df_price_variation[self._valuation_feature] = (
                    self._df_price_variation[self._valuation_feature].astype("float32")
                )

    def _reset_memory(self):
        """Resets the environment's memory."""
        date_time = self._sorted_times[self._time_index]
        # memorize portfolio value each step
        self._asset_memory = {
            "initial": [self._initial_amount],
            "final": [self._initial_amount],
        }
        # memorize portfolio return and reward each step
        self._portfolio_return_memory = [0]
        self._portfolio_reward_memory = [0]
        # initial action: all money is allocated in cash
        self._actions_memory = [np.array([1] + [0] * self._stock_dim, dtype=np.float32)]
        # memorize portfolio weights at the ending of time step
        self._final_weights = [np.array([1] + [0] * self._stock_dim, dtype=np.float32)]
        # memorize datetimes
        self._date_memory = [date_time]

    def _standardize_state(self, state):
        """Standardize the state given the observation space. If "return_last_action"
        is set to False, a three-dimensional box is returned. If it's set to True, a
        dictionary is returned. The dictionary follows the standard below::

            {
            "state": Three-dimensional box representing the current state,
            "last_action": One-dimensional box representing the last action
            }
        """
        last_action = self._actions_memory[-1]
        if self._return_last_action:
            return {"state": state, "last_action": last_action}
        else:
            return state

    def _normalize_dataframe(self, normalize):
        """ "Normalizes the environment's dataframe.

        Args:
            normalize: Defines the normalization method applied to the dataframe.
                Possible values are "by_previous_time", "by_fist_time_window_value",
                "by_COLUMN_NAME" (where COLUMN_NAME must be changed to a real column
                name) and a custom function. If None no normalization is done.

        Note:
            If a custom function is used in the normalization, it must have an
            argument representing the environment's dataframe.
        """
        if type(normalize) == str:
            if normalize == "by_fist_time_window_value":
                print(
                    "Normalizing {} by first time window value...".format(
                        self._features
                    )
                )
                self._df = self._temporal_variation_df(self._time_window - 1)
            elif normalize == "by_previous_time":
                print("Normalizing {} by previous time...".format(self._features))
                self._df = self._temporal_variation_df()
            elif normalize.startswith("by_"):
                normalizer_column = normalize[3:]
                print("Normalizing {} by {}".format(self._features, normalizer_column))
                for column in self._features:
                    self._df[column] = self._df[column] / self._df[normalizer_column]
        elif callable(normalize):
            print("Applying custom normalization function...")
            self._df = normalize(self._df)
        else:
            print("No normalization was performed.")

    def _temporal_variation_df(self, periods=1):
        """Calculates the temporal variation dataframe. For each feature, this
        dataframe contains the rate of the current feature's value and the last
        feature's value given a period. It's used to normalize the dataframe.

        Args:
            periods: Periods (in time indexes) to calculate temporal variation.

        Returns:
            Temporal variation dataframe.
        """
        shifted = self._df.groupby(self._tic_column, sort=False)[self._features].shift(
            periods=periods
        )
        df_temporal_variation = self._df.copy()
        df_temporal_variation[self._features] = (
            df_temporal_variation[self._features] / shifted
        )
        df_temporal_variation[self._features] = df_temporal_variation[
            self._features
        ].fillna(1)
        return df_temporal_variation.reset_index(drop=True)

    def _seed(self, seed=None):
        """Seeds the sources of randomness of this environment to guarantee
        reproducibility.

        Args:
            seed: Seed value to be applied.

        Returns:
            Seed value applied.
        """
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def get_sb_env(self, env_number=1):
        """Generates an environment compatible with Stable Baselines 3. The
        generated environment is a vectorized version of the current one.

        Returns:
            A tuple with the generated environment and an initial observation.
        """
        e = DummyVecEnv([lambda: self] * env_number)
        obs = e.reset()
        return e, obs
