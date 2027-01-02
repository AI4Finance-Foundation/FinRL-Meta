from __future__ import annotations

import datetime
import sys
import types
import warnings

import numpy as np
import pytest
import torch
from torch import nn

import meta.env_stock_trading.env_stock_papertrading as pt_mod
from meta.env_stock_trading.env_stock_papertrading import (
    AlpacaPaperTrading,
    StockEnvEmpty,
    _to_utc_timestamp,
)


class _FakeAccount:
    def __init__(self, cash: float = 100000.0, last_equity: float = 100000.0):
        self.cash = str(cash)
        self.last_equity = str(last_equity)


class _FakePosition:
    def __init__(self, symbol: str, qty: float, side: str = "long"):
        self.symbol = symbol
        self.qty = str(qty)
        self.side = side


class _FakeOrder:
    def __init__(self, order_id: str):
        self.id = order_id


class _FakeClock:
    def __init__(self, is_open: bool, timestamp, next_open, next_close):
        self.is_open = is_open
        self.timestamp = timestamp
        self.next_open = next_open
        self.next_close = next_close


class _FakeAlpacaClient:
    def __init__(
        self,
        cash: float = 100000.0,
        positions=None,
        fail_symbols=None,
        clocks=None,
    ):
        self.account = _FakeAccount(cash=cash)
        self.positions = list(positions or [])
        self.fail_symbols = set(fail_symbols or [])
        self.attempted_orders = []
        self.submitted_orders = []
        self.cancelled_orders = []
        self.open_orders = [_FakeOrder("ord-1")]
        self.clocks = list(clocks or [])
        self.get_clock_calls = 0
        self.get_account_calls = 0

    def list_orders(self, status="open"):
        return list(self.open_orders)

    def cancel_order(self, order_id):
        self.cancelled_orders.append(order_id)

    def list_positions(self):
        return list(self.positions)

    def get_account(self):
        self.get_account_calls += 1
        return self.account

    def get_clock(self):
        self.get_clock_calls += 1
        if len(self.clocks) > 1:
            return self.clocks.pop(0)
        return self.clocks[0]

    def submit_order(self, symbol, qty, side, order_type, time_in_force):
        if symbol in self.fail_symbols:
            raise RuntimeError(f"Broker rejected {symbol}")
        self.submitted_orders.append((symbol, qty, side, order_type, time_in_force))
        self.attempted_orders.append((symbol, qty, side, order_type, time_in_force))
        if side == "buy":
            self.account.cash = str(max(0.0, float(self.account.cash) - qty * 100.0))
        else:
            self.account.cash = str(float(self.account.cash) + qty * 100.0)


class _FakeFetcher:
    def __init__(self, n_tickers: int, n_tech: int = 4, turbulence: float = 12.0):
        self.n_tickers = n_tickers
        self.n_tech = n_tech
        self.turbulence = turbulence
        self.calls = []
        self.zero_price_indices = set()

    def fetch_latest_data(self, ticker_list, time_interval, tech_indicator_list):
        self.calls.append((list(ticker_list), time_interval, list(tech_indicator_list)))
        n = len(ticker_list)
        price = np.linspace(50.0, 150.0, n, dtype=np.float64)
        for idx in self.zero_price_indices:
            price[idx] = 0.0
        tech = np.linspace(-1.0, 1.0, self.n_tech, dtype=np.float64)
        return price, tech, np.array([self.turbulence], dtype=np.float64)


class _DummyActor(nn.Module):
    def __init__(self, action_dim: int):
        super().__init__()
        self.action_dim = action_dim
        self.bias = nn.Parameter(torch.zeros(action_dim))

    def forward(self, x):
        batch = x.shape[0]
        return self.bias.unsqueeze(0).expand(batch, -1)


def _install_stub_elegantrl(monkeypatch, actor: nn.Module):
    erl = types.ModuleType("elegantrl")
    erl_agent = types.ModuleType("elegantrl.agent")
    erl_run = types.ModuleType("elegantrl.run")

    class _AgentPPO:
        pass

    class _Arguments:
        def __init__(self, agent, env):
            self.agent = agent
            self.env = env
            self.cwd = None
            self.net_dim = None

    class _LoadedAgent:
        def __init__(self):
            self.act = actor
            self.device = torch.device("cpu")

    erl_agent.AgentPPO = _AgentPPO
    erl_run.Arguments = _Arguments
    erl_run.init_agent = lambda args, gpu_id=0: _LoadedAgent()
    erl.agent = erl_agent
    erl.run = erl_run

    monkeypatch.setitem(sys.modules, "elegantrl", erl)
    monkeypatch.setitem(sys.modules, "elegantrl.agent", erl_agent)
    monkeypatch.setitem(sys.modules, "elegantrl.run", erl_run)


def _make_trader(
    monkeypatch,
    tickers,
    actor,
    client=None,
    fetcher=None,
    time_interval="1Min",
    turbulence_thresh=30,
    max_stock=1e2,
):
    _install_stub_elegantrl(monkeypatch, actor)
    client = client or _FakeAlpacaClient()
    fetcher = fetcher or _FakeFetcher(len(tickers))
    return AlpacaPaperTrading(
        ticker_list=tickers,
        time_interval=time_interval,
        drl_lib="elegantrl",
        agent="ppo",
        cwd="/tmp/unused",
        net_dim=32,
        state_dim=3 + 3 * len(tickers) + 4,
        action_dim=len(tickers),
        API_KEY="key",
        API_SECRET="secret",
        API_BASE_URL="https://paper-api.alpaca.markets",
        tech_indicator_list=["macd", "rsi", "bb", "adx"],
        turbulence_thresh=turbulence_thresh,
        max_stock=max_stock,
        alpaca_client=client,
        data_fetcher=fetcher,
    )


def test_sigmoid_sign_numerical_stability_and_zero_thresh():
    # Extreme negative and positive inputs must never overflow or emit RuntimeWarning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        vals = np.array([-1e6, -500.0, -30.0, 0.0, 30.0, 500.0, 1e6], dtype=np.float64)
        res = AlpacaPaperTrading.sigmoid_sign(vals, 30.0)
    assert not caught, f"Unexpected warnings: {[str(w.message) for w in caught]}"
    assert np.all(np.isfinite(res))
    # Exact formula parity on moderate range
    mod = np.array([-15.0, 0.0, 15.0, 45.0], dtype=np.float64)
    expected = (1.0 / (1.0 + np.exp(-(mod / 30.0) * np.e)) - 0.5) * 30.0
    np.testing.assert_allclose(
        AlpacaPaperTrading.sigmoid_sign(mod, 30.0), expected, rtol=1e-13, atol=1e-15
    )
    # Scalar input returns scalar float; thresh=0 must not divide by zero
    assert isinstance(AlpacaPaperTrading.sigmoid_sign(15.0, 30.0), float)
    z_res = AlpacaPaperTrading.sigmoid_sign(np.array([1.0, -2.0]), 0.0)
    np.testing.assert_array_equal(z_res, np.zeros(2))

    # 0-D np.ndarray input must not raise TypeError and must match scalar value
    arr0 = np.array(15.0)
    res0 = AlpacaPaperTrading.sigmoid_sign(arr0, 30.0)
    assert float(res0) == pytest.approx(expected[2], rel=1e-13, abs=1e-15)
    assert float(arr0) == 15.0
    assert float(AlpacaPaperTrading.sigmoid_sign(np.array(15.0), 0.0)) == 0.0
    assert np.isfinite(float(AlpacaPaperTrading.sigmoid_sign(np.array(1e6), 30.0)))
    assert np.isfinite(float(AlpacaPaperTrading.sigmoid_sign(np.array(-1e6), 30.0)))


def test_to_utc_timestamp_aware_and_naive():
    # Non-UTC aware datetime (EDT = UTC-4): 10:00 EDT == 14:00 UTC
    edt = datetime.timezone(datetime.timedelta(hours=-4))
    dt_aware = datetime.datetime(2025, 6, 2, 10, 0, 0, tzinfo=edt)
    dt_utc = datetime.datetime(2025, 6, 2, 14, 0, 0, tzinfo=datetime.timezone.utc)
    assert _to_utc_timestamp(dt_aware) == pytest.approx(dt_utc.timestamp())

    # Naive datetime treated as UTC for backward compatibility
    dt_naive = datetime.datetime(2025, 6, 2, 14, 0, 0)
    assert _to_utc_timestamp(dt_naive) == pytest.approx(dt_utc.timestamp())


def test_get_state_caches_fetcher_o1_symbol_lookup_and_short_sign(monkeypatch):
    tickers = ["AAPL", "MSFT", "GOOG"]
    positions = [
        _FakePosition("AAPL", 25, side="long"),
        _FakePosition("MSFT", 40, side="short"),
        _FakePosition("EXTRA_UNTRACKED", 999, side="long"),
    ]
    client = _FakeAlpacaClient(cash=50000.0, positions=positions)
    fetcher = _FakeFetcher(len(tickers), n_tech=4, turbulence=45.0)
    trader = _make_trader(
        monkeypatch,
        tickers,
        _DummyActor(3),
        client=client,
        fetcher=fetcher,
        time_interval="5Min",
    )

    s1 = trader.get_state()
    s2 = trader.get_state()

    # Fetcher cached (not recreated per bar) and configured time_interval respected
    assert len(fetcher.calls) == 2
    assert fetcher.calls[0][1] == "5Min"
    assert fetcher.calls[1][1] == "5Min"

    # Exact dtype, shape, non-aliasing copy
    assert s1.dtype == np.float32
    assert s1.shape == (3 + 3 * 3 + 4,)
    assert s1 is not s2
    assert not np.shares_memory(s1, s2)

    # Signed positions: long=+25, short=-40, untracked skipped safely
    np.testing.assert_array_equal(trader.stocks, np.array([25.0, -40.0, 0.0]))
    assert trader.turbulence_bool == 1
    assert trader.cash == pytest.approx(50000.0)

    # Parity against explicit reference formula
    price = np.linspace(50.0, 150.0, 3, dtype=np.float64)
    tech = np.linspace(-1.0, 1.0, 4, dtype=np.float64)
    expected_turb = (
        (1.0 / (1.0 + np.exp(-(45.0 / 30.0) * np.e)) - 0.5) * 30.0 * (2.0**-5)
    )
    expected_state = np.hstack(
        (
            np.array(50000.0 * 2**-12, dtype=np.float32),
            np.array(expected_turb, dtype=np.float32),
            1,
            price * 2**-6,
            np.array([25.0, -40.0, 0.0]) * 2**-6,
            np.array([0, 0, 0]),
            tech * 2**-7,
        )
    ).astype(np.float32)
    np.testing.assert_allclose(s1, expected_state, rtol=1e-6, atol=1e-6)


def test_trade_no_bogus_threads_zero_price_guard_and_cooldown_semantics(monkeypatch):
    tickers = ["AAPL", "MSFT", "ZERO_PX", "FAIL_BUY"]
    actor = _DummyActor(4)
    # Action vector: sell 20 AAPL, sell 15 MSFT (unheld -> skip), buy 20 ZERO_PX (price=0 -> skip), buy 20 FAIL_BUY (rejected)
    with torch.no_grad():
        actor.bias.copy_(torch.tensor([-0.20, -0.15, 0.20, 0.20]))

    positions = [_FakePosition("AAPL", 30, side="long")]
    client = _FakeAlpacaClient(
        cash=5000.0, positions=positions, fail_symbols={"FAIL_BUY"}
    )
    fetcher = _FakeFetcher(len(tickers), n_tech=4, turbulence=10.0)
    fetcher.zero_price_indices = {2}

    trader = _make_trader(
        monkeypatch, tickers, actor, client=client, fetcher=fetcher, max_stock=100.0
    )

    # Spy on threading.Thread to prove zero OS threads are spawned during trade()
    thread_calls = []
    import threading

    orig_thread = threading.Thread

    def _forbid_thread(*args, **kwargs):
        thread_calls.append((args, kwargs))
        return orig_thread(*args, **kwargs)

    monkeypatch.setattr(threading, "Thread", _forbid_thread)
    trader.trade()

    assert thread_calls == [], f"Unexpected OS threads spawned: {thread_calls}"

    # Only AAPL sell(20) succeeded and FAIL_BUY buy(50) was attempted & rejected; MSFT (0 held) and ZERO_PX (price=0) skipped
    assert len(client.submitted_orders) == 1
    assert client.submitted_orders[0][:3] == ("AAPL", 20, "sell")
    assert len(client.attempted_orders) == 1
    assert trader.cash == pytest.approx(
        7000.0
    )  # 5000 + 20*100 from AAPL sell, FAIL_BUY rejected

    # Cooldown reset ONLY for AAPL (succeeded), NOT for FAIL_BUY (rejected) or skipped tickers
    assert trader.stocks_cd[0] == 0
    assert trader.stocks_cd[1] == 1
    assert trader.stocks_cd[2] == 1
    assert trader.stocks_cd[3] == 1
    assert trader.stocks[0] == pytest.approx(10.0)


def test_turbulence_liquidation_and_await_market_open_single_clock_rpc(monkeypatch):
    tickers = ["AAPL", "MSFT"]
    actor = _DummyActor(2)
    with torch.no_grad():
        actor.bias.copy_(torch.tensor([0.5, 0.5]))

    positions = [
        _FakePosition("AAPL", 15, side="long"),
        _FakePosition("MSFT", 10, side="short"),
        _FakePosition("OTHER", 5, side="long"),
    ]
    client = _FakeAlpacaClient(cash=10000.0, positions=positions)
    fetcher = _FakeFetcher(len(tickers), n_tech=4, turbulence=99.0)
    trader = _make_trader(
        monkeypatch,
        tickers,
        actor,
        client=client,
        fetcher=fetcher,
        turbulence_thresh=30.0,
    )

    trader.trade()
    assert trader.turbulence_bool == 1
    assert client.submitted_orders == [
        ("AAPL", 15, "sell", "market", "day"),
        ("MSFT", 10, "buy", "market", "day"),
        ("OTHER", 5, "sell", "market", "day"),
    ]
    np.testing.assert_array_equal(trader.stocks, np.array([0.0, 0.0]))
    np.testing.assert_array_equal(trader.stocks_cd, np.array([0, 0]))

    # awaitMarketOpen should call get_clock() only once when already open
    open_clock = _FakeClock(
        is_open=True,
        timestamp=datetime.datetime(2025, 6, 2, 14, 0, tzinfo=datetime.timezone.utc),
        next_open=datetime.datetime(2025, 6, 3, 13, 30, tzinfo=datetime.timezone.utc),
        next_close=datetime.datetime(2025, 6, 2, 20, 0, tzinfo=datetime.timezone.utc),
    )
    client2 = _FakeAlpacaClient(clocks=[open_clock])
    trader.alpaca = client2
    trader.awaitMarketOpen()
    assert client2.get_clock_calls == 1


def test_test_latency_positive_and_stock_env_empty_gym_contract(monkeypatch):
    trader = _make_trader(monkeypatch, ["AAPL", "MSFT"], _DummyActor(2))
    lat = trader.test_latency(test_times=3)
    assert lat >= 0.0
    with pytest.raises(ValueError):
        trader.test_latency(test_times=0)

    env = StockEnvEmpty({"state_dim": 7, "action_dim": 2})
    obs, info = env.reset()
    assert obs.shape == (7,) and obs.dtype == np.float32
    assert info == {}
    obs2, rew, terminated, truncated, info2 = env.step(np.zeros(2, dtype=np.float32))
    assert obs2.shape == (7,) and obs2.dtype == np.float32
    assert rew == 0.0 and terminated is True and truncated is False and info2 == {}


def test_trade_non_finite_cash_and_get_state_2d_price_ravel(monkeypatch):
    class _InfCashFetcher(_FakeFetcher):
        def fetch_latest_data(self, ticker_list, time_interval, tech_indicator_list):
            n = len(ticker_list)
            price = np.linspace(50.0, 100.0, n, dtype=np.float64).reshape(n, 1)
            tech = np.linspace(-1.0, 1.0, self.n_tech, dtype=np.float64)
            return price, tech, np.array([10.0], dtype=np.float64)

    tickers = ["AAPL", "MSFT"]
    actor = _DummyActor(2)
    with torch.no_grad():
        actor.bias.copy_(torch.tensor([0.5, 0.5]))
    client = _FakeAlpacaClient(cash=10000.0)
    trader = _make_trader(
        monkeypatch, tickers, actor, client=client, fetcher=_InfCashFetcher(2)
    )
    state = trader.get_state()
    assert state.shape == (3 + 3 * 2 + 4,)
    # Infinite cash must be skipped safely without inf // px -> nan -> ValueError
    client.account.cash = "inf"
    trader.trade()
    assert client.submitted_orders == []
