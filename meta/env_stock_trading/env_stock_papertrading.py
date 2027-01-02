from __future__ import annotations

import datetime
import math
import time
from typing import Any
from typing import Dict
from typing import Optional

import numpy as np
import pandas as pd
import torch

try:
    import gym
except ImportError:  # pragma: no cover - fallback for gymnasium-only environments
    import gymnasium as gym

try:
    import alpaca_trade_api as tradeapi

    _HAS_ALPACA = True
except ImportError:  # pragma: no cover - optional dependency
    tradeapi = None
    _HAS_ALPACA = False

try:
    from meta.data_processors.alpaca import Alpaca

    _HAS_ALPACA_PROCESSOR = True
except ImportError:  # pragma: no cover - optional dependency
    Alpaca = None
    _HAS_ALPACA_PROCESSOR = False


_SCALE_CASH = np.float32(2.0**-12)
_SCALE_PRICE = np.float32(2.0**-6)
_SCALE_TECH = np.float32(2.0**-7)
_SCALE_TURBULENCE = np.float32(2.0**-5)
_EULER = float(np.e)


def _to_utc_timestamp(dt: datetime.datetime) -> float:
    """Convert a naive or timezone-aware datetime to a POSIX UTC timestamp."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=datetime.timezone.utc).timestamp()
    return dt.astimezone(datetime.timezone.utc).timestamp()


def _resolve_signed_qty(position: Any) -> int:
    """Return signed share quantity for an Alpaca position (negative for shorts)."""
    raw_qty = int(float(position.qty))
    side = getattr(position, "side", "long")
    if side == "short":
        return -abs(raw_qty)
    return raw_qty


def _create_alpaca_processor(api: Any, time_interval: str) -> Any:
    """Instantiate the Alpaca data processor across current and legacy signatures."""
    if Alpaca is None:
        return None
    try:
        return Alpaca(
            data_source="alpaca",
            start_date="",
            end_date="",
            time_interval=time_interval,
            API=api,
        )
    except TypeError:
        return Alpaca(api=api)


class AlpacaPaperTrading:
    def __init__(
        self,
        ticker_list,
        time_interval,
        drl_lib,
        agent,
        cwd,
        net_dim,
        state_dim,
        action_dim,
        API_KEY,
        API_SECRET,
        API_BASE_URL,
        tech_indicator_list,
        turbulence_thresh=30,
        max_stock=1e2,
        latency=None,
        alpaca_client: Optional[Any] = None,
        data_fetcher: Optional[Any] = None,
    ):
        # load agent
        self.drl_lib = drl_lib
        if agent == "ppo":
            if drl_lib == "elegantrl":
                from elegantrl.agent import AgentPPO
                from elegantrl.run import Arguments, init_agent

                # load agent
                config = {
                    "state_dim": state_dim,
                    "action_dim": action_dim,
                }
                args = Arguments(agent=AgentPPO, env=StockEnvEmpty(config))
                args.cwd = cwd
                args.net_dim = net_dim
                # load agent
                try:
                    agent = init_agent(args, gpu_id=0)
                    self.act = agent.act
                    self.device = agent.device
                except Exception:
                    raise ValueError("Fail to load agent!")

            elif drl_lib == "rllib":
                from ray.rllib.agents import ppo
                from ray.rllib.agents.ppo.ppo import PPOTrainer

                config = ppo.DEFAULT_CONFIG.copy()
                config["env"] = StockEnvEmpty
                config["log_level"] = "WARN"
                config["env_config"] = {
                    "state_dim": state_dim,
                    "action_dim": action_dim,
                }
                trainer = PPOTrainer(env=StockEnvEmpty, config=config)
                try:
                    trainer.restore(cwd)
                    self.agent = trainer
                    print("Restoring from checkpoint path", cwd)
                except Exception:
                    raise ValueError("Fail to load agent!")

            elif drl_lib == "stable_baselines3":
                from stable_baselines3 import PPO

                try:
                    # load agent
                    self.model = PPO.load(cwd)
                    print("Successfully load model", cwd)
                except Exception:
                    raise ValueError("Fail to load agent!")

            else:
                raise ValueError(
                    "The DRL library input is NOT supported yet. Please check your input."
                )

        else:
            raise ValueError("Agent input is NOT supported yet.")

        # connect to Alpaca trading API
        if alpaca_client is not None:
            self.alpaca = alpaca_client
        else:
            if tradeapi is None:
                raise ValueError(
                    "Fail to connect Alpaca. Please install alpaca-trade-api and check credentials."
                )
            try:
                self.alpaca = tradeapi.REST(API_KEY, API_SECRET, API_BASE_URL, "v2")
            except Exception:
                raise ValueError(
                    "Fail to connect Alpaca. Please check account info and internet connection."
                )

        # read trading time interval
        self.raw_time_interval = time_interval
        if time_interval == "1s":
            self.time_interval = 1
        elif time_interval == "5s":
            self.time_interval = 5
        elif time_interval == "1Min":
            self.time_interval = 60
        elif time_interval == "5Min":
            self.time_interval = 60 * 5
        elif time_interval == "15Min":
            self.time_interval = 60 * 15
        else:
            raise ValueError("Time interval input is NOT supported yet.")

        # read trading settings
        self.tech_indicator_list = tech_indicator_list
        self.turbulence_thresh = turbulence_thresh
        self.max_stock = max_stock

        # initialize account
        self.stockUniverse = list(ticker_list)
        num_tickers = len(self.stockUniverse)
        self.stocks = np.zeros(num_tickers, dtype=np.float64)  # stocks holding
        self.stocks_cd = np.zeros(num_tickers, dtype=np.int64)
        self.cash: Optional[float] = None  # cash record
        self.stocks_df = pd.DataFrame(
            self.stocks, columns=["stocks"], index=self.stockUniverse
        )
        self.asset_list = []
        self.price = np.zeros(num_tickers, dtype=np.float64)
        self.turbulence_bool = 0
        self.equities = []

        # Cached lookup structures and pre-allocated state buffer
        self._ticker_to_idx: Dict[str, int] = {
            sym: idx for idx, sym in enumerate(self.stockUniverse)
        }
        self._ticker_map_universe = self.stockUniverse
        self._data_fetcher = data_fetcher
        self._alpaca_processor: Optional[Any] = None
        self._state_buf: Optional[np.ndarray] = None
        self._stocks_buf: np.ndarray = np.zeros(num_tickers, dtype=np.float64)

    def _get_ticker_index_map(self) -> Dict[str, int]:
        """Return cached symbol->index map, rebuilding only if stockUniverse changed."""
        if self._ticker_map_universe is not self.stockUniverse or len(
            self._ticker_to_idx
        ) != len(self.stockUniverse):
            self._ticker_to_idx = {
                sym: idx for idx, sym in enumerate(self.stockUniverse)
            }
            self._ticker_map_universe = self.stockUniverse
            if len(self._stocks_buf) != len(self.stockUniverse):
                self._stocks_buf = np.zeros(len(self.stockUniverse), dtype=np.float64)
            self._state_buf = None
        return self._ticker_to_idx

    def _get_data_fetcher(self) -> Any:
        """Return cached data fetcher/processor to avoid per-bar instantiation."""
        if self._data_fetcher is not None:
            return self._data_fetcher
        if self._alpaca_processor is None:
            self._alpaca_processor = _create_alpaca_processor(
                self.alpaca, self.raw_time_interval
            )
            if self._alpaca_processor is None:
                raise RuntimeError(
                    "Alpaca data processor is unavailable; install alpaca-trade-api "
                    "and pandas-market-calendars, or pass data_fetcher."
                )
        return self._alpaca_processor

    def test_latency(self, test_times=10):
        test_times = int(test_times)
        if test_times <= 0:
            raise ValueError("test_times must be a positive integer.")
        t0 = time.perf_counter()
        for _ in range(test_times):
            self.get_state()
        latency = (time.perf_counter() - t0) / test_times
        print("latency for data processing: ", latency)
        return latency

    def run(self):
        orders = self.alpaca.list_orders(status="open")
        for order in orders:
            self.alpaca.cancel_order(order.id)

        # Wait for market to open.
        print("Waiting for market to open...")
        self.awaitMarketOpen()
        print("Market opened.")
        while True:
            # Figure out when the market will close so we can prepare to sell beforehand.
            clock = self.alpaca.get_clock()
            closingTime = _to_utc_timestamp(clock.next_close)
            currTime = _to_utc_timestamp(clock.timestamp)
            self.timeToClose = closingTime - currTime

            if self.timeToClose < 60:
                # Close all positions when 1 minute til market close.
                print("Market closing soon. Stop trading.")
                break

            self.trade()
            last_equity = float(self.alpaca.get_account().last_equity)
            cur_time = time.time()
            self.equities.append([cur_time, last_equity])
            time.sleep(self.time_interval)

    def awaitMarketOpen(self):
        clock = self.alpaca.get_clock()
        while not clock.is_open:
            openingTime = _to_utc_timestamp(clock.next_open)
            currTime = _to_utc_timestamp(clock.timestamp)
            timeToOpen = int((openingTime - currTime) / 60)
            print(str(timeToOpen) + " minutes til market open.")
            time.sleep(60)
            clock = self.alpaca.get_clock()

    def trade(self):
        state = self.get_state()

        if self.drl_lib == "elegantrl":
            with torch.no_grad():
                s_tensor = torch.from_numpy(state[None, :])
                if self.device is not None and s_tensor.device != torch.device(
                    self.device
                ):
                    s_tensor = s_tensor.to(self.device)
                a_tensor = self.act(s_tensor)
                action = a_tensor.detach().cpu().numpy()[0]

            action = (action * self.max_stock).astype(int)

        elif self.drl_lib == "rllib":
            action = self.agent.compute_single_action(state)

        elif self.drl_lib == "stable_baselines3":
            action = self.model.predict(state)[0]

        else:
            raise ValueError(
                "The DRL library input is NOT supported yet. Please check your input."
            )

        self.stocks_cd += 1
        if self.turbulence_bool == 0:
            min_action = 10  # stock_cd
            for index in np.flatnonzero(action < -min_action):  # sell_index
                held = int(self.stocks[index])
                if held <= 0:
                    continue
                qty = min(held, abs(int(action[index])))
                if qty <= 0:
                    continue
                respSO = []
                self.submitOrder(qty, self.stockUniverse[index], "sell", respSO)
                if respSO and respSO[-1]:
                    self.cash = float(self.alpaca.get_account().cash)
                    self.stocks[index] = max(0.0, float(self.stocks[index]) - qty)
                    self.stocks_cd[index] = 0

            if self.cash is None:
                self.cash = float(self.alpaca.get_account().cash)
            for index in np.flatnonzero(action > min_action):  # buy_index
                tmp_cash = self.cash if self.cash > 0.0 else 0.0
                px = float(self.price[index])
                if (
                    tmp_cash <= 0.0
                    or not np.isfinite(tmp_cash)
                    or not np.isfinite(px)
                    or px <= 0.0
                ):
                    continue
                buy_num_shares = min(tmp_cash // px, abs(int(action[index])))
                qty = abs(int(buy_num_shares))
                if qty <= 0:
                    continue
                respSO = []
                self.submitOrder(qty, self.stockUniverse[index], "buy", respSO)
                if respSO and respSO[-1]:
                    self.cash = float(self.alpaca.get_account().cash)
                    self.stocks[index] = float(self.stocks[index]) + qty
                    self.stocks_cd[index] = 0

        else:  # sell all when turbulence
            positions = self.alpaca.list_positions()
            ticker_map = self._get_ticker_index_map()
            closed_any = False
            for position in positions:
                orderSide = (
                    "sell" if getattr(position, "side", "long") == "long" else "buy"
                )
                qty = abs(int(float(position.qty)))
                if qty <= 0:
                    continue
                respSO = []
                self.submitOrder(qty, position.symbol, orderSide, respSO)
                if respSO and respSO[-1]:
                    closed_any = True
                    idx = ticker_map.get(position.symbol)
                    if idx is not None:
                        self.stocks[idx] = 0.0

            if closed_any:
                self.stocks_cd[:] = 0

    def get_state(self):
        fetcher = self._get_data_fetcher()
        price, tech, turbulence = fetcher.fetch_latest_data(
            ticker_list=self.stockUniverse,
            time_interval=self.raw_time_interval,
            tech_indicator_list=self.tech_indicator_list,
        )
        price_arr = np.asarray(price, dtype=np.float64).ravel()
        tech_arr = np.asarray(tech, dtype=np.float32).ravel()
        n = len(self.stockUniverse)
        if price_arr.shape[0] != n:
            raise ValueError(
                f"Expected {n} prices for stockUniverse, got {price_arr.shape[0]}."
            )

        if isinstance(turbulence, (int, float, np.floating, np.integer)):
            turb_scalar = float(turbulence)
        else:
            turb_scalar = float(np.asarray(turbulence, dtype=np.float64).reshape(-1)[0])
        self.turbulence_bool = 1 if turb_scalar >= self.turbulence_thresh else 0
        turb_val = self.sigmoid_sign(turb_scalar, self.turbulence_thresh) * float(
            _SCALE_TURBULENCE
        )

        positions = self.alpaca.list_positions()
        ticker_map = self._get_ticker_index_map()
        stocks_buf = self._stocks_buf
        stocks_buf.fill(0.0)
        for position in positions:
            ind = ticker_map.get(position.symbol)
            if ind is not None:
                stocks_buf[ind] = float(_resolve_signed_qty(position))

        cash = float(self.alpaca.get_account().cash)
        self.cash = cash
        self.stocks = stocks_buf.copy()
        self.price = price_arr

        total_dim = 3 + 3 * n + tech_arr.size
        buf = self._state_buf
        if buf is None or buf.shape[0] != total_dim:
            buf = np.empty(total_dim, dtype=np.float32)
            self._state_buf = buf

        buf[0] = self.cash * float(_SCALE_CASH)
        buf[1] = turb_val
        buf[2] = self.turbulence_bool
        buf[3 : 3 + n] = price_arr * _SCALE_PRICE
        buf[3 + n : 3 + 2 * n] = stocks_buf * _SCALE_PRICE
        buf[3 + 2 * n : 3 + 3 * n] = self.stocks_cd
        buf[3 + 3 * n :] = tech_arr * _SCALE_TECH
        return buf.copy()

    def submitOrder(self, qty, stock, side, resp):
        if qty > 0:
            try:
                self.alpaca.submit_order(stock, qty, side, "market", "day")
                print(
                    "Market order of | "
                    + str(qty)
                    + " "
                    + stock
                    + " "
                    + side
                    + " | completed."
                )
                resp.append(True)
            except Exception:
                print(
                    "Order of | "
                    + str(qty)
                    + " "
                    + stock
                    + " "
                    + side
                    + " | did not go through."
                )
                resp.append(False)
        else:
            print(
                "Quantity is 0, order of | "
                + str(qty)
                + " "
                + stock
                + " "
                + side
                + " | not completed."
            )
            resp.append(True)

    @staticmethod
    def sigmoid_sign(ary, thresh):
        """Overflow-free centered sigmoid scaling ``((1 / (1 + exp(-e * ary / thresh))) - 0.5) * thresh``."""
        thresh_f = float(thresh)
        if np.isscalar(ary):
            if thresh_f == 0.0:
                return 0.0
            z = -float(ary) * (_EULER / thresh_f)
            if z > 500.0:
                z = 500.0
            elif z < -500.0:
                z = -500.0
            return (1.0 / (1.0 + math.exp(z)) - 0.5) * thresh_f
        arr = np.asarray(ary, dtype=np.float64)
        if thresh_f == 0.0:
            return np.zeros_like(arr, dtype=np.float64)
        # Single-buffer in-place evaluation: clamp exponent to [-500, 500] so
        # exp(500) < 1.5e217 (no overflow) and exp(-500) < 1e-217 (exact in float64).
        z = np.empty_like(arr, dtype=np.float64)
        np.multiply(arr, -_EULER / thresh_f, out=z)
        np.clip(z, -500.0, 500.0, out=z)
        np.exp(z, out=z)
        z += 1.0
        np.reciprocal(z, out=z)
        z -= 0.5
        z *= thresh_f
        return z


class StockEnvEmpty(gym.Env):
    # Empty Env used for loading rllib / elegantrl agent
    def __init__(self, config):
        state_dim = config["state_dim"]
        action_dim = config["action_dim"]
        self.env_num = 1
        self.max_step = 10000
        self.env_name = "StockEnvEmpty"
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.if_discrete = False
        self.target_return = 9999
        self._zero_state = np.zeros(state_dim, dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            low=-3000, high=3000, shape=(state_dim,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1, high=1, shape=(action_dim,), dtype=np.float32
        )

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            super().reset(seed=seed)
        return self._zero_state.copy(), {}

    def step(self, actions):
        return self._zero_state.copy(), 0.0, True, False, {}
