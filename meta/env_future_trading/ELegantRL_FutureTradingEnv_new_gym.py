import os
from typing import List
from typing import Optional

import numpy as np
import numpy.random as rd
import pandas as pd
import torch as th

Ary = np.ndarray
DataDir = "./dlmd"

"""load csv"""


def split_df_by_time(df: pd.DataFrame, time_col: str) -> List[pd.DataFrame]:
    """
    将包含日期时间列的 DataFrame 按照连续时间段分成多个小 DataFrame

    参数：
    df：包含日期时间列的 Pandas DataFrame
    time_col：日期时间列的名称

    返回值：
    一个列表，其中每个元素都是按照连续时间段分好的 DataFrame。
    """
    n = len(df)
    if n == 0:
        return []

    diffs = df[time_col].diff().to_numpy()
    breakpoints = np.flatnonzero(diffs > pd.Timedelta(minutes=10))

    dfs: List[pd.DataFrame] = []
    start = 0
    for bp in breakpoints:
        bp_i = int(bp)
        if bp_i > start:
            dfs.append(df.iloc[start:bp_i])
        start = bp_i
    if start < n:
        dfs.append(df.iloc[start:n])

    return dfs


def get_data_of_arys_from_df(df: pd.DataFrame):
    if df.empty:
        raise ValueError("Cannot extract market data arrays from an empty DataFrame.")

    data = type("", (), {})()
    time_col = "ExchangeTS"

    data.ins_id = df.iloc[0]["InstrumentID"]
    data.beg_ts = df.iloc[0][time_col]
    data.end_ts = df.iloc[-1][time_col]

    data.ap1 = df["AskPrice1"].to_numpy(copy=False)
    data.bp1 = df["BidPrice1"].to_numpy(copy=False)

    data.av1 = df["AskVolume1"].to_numpy(copy=False)
    data.bv1 = df["BidVolume1"].to_numpy(copy=False)

    data.px0 = df["LastPrice"].to_numpy(copy=False)
    vol_raw = df["Volume"].to_numpy(copy=False)
    vol = np.empty(vol_raw.shape[0], dtype=vol_raw.dtype)
    vol[0] = vol_raw[0]
    if vol_raw.shape[0] > 1:
        np.subtract(vol_raw[1:], vol_raw[:-1], out=vol[1:])
    data.vol = vol
    return data


"""week factors"""


def _prefix_sum_f64(ary0: np.ndarray) -> tuple:
    arr = np.asarray(ary0, dtype=np.float64)
    n = arr.shape[0]
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    if n > 0:
        np.cumsum(arr, out=cs[1:])
    return arr, cs, n


def moving_average(ary0, k: int) -> np.ndarray:
    if k <= 0:
        raise ValueError(f"Window size k must be positive, got {k}.")
    arr, cs, n = _prefix_sum_f64(ary0)
    if n == 0:
        return arr.copy()

    out = np.empty(n, dtype=np.float64)
    prefix = min(k - 1, n)
    if prefix > 0:
        inv = 1.0 / np.arange(1, prefix + 1, dtype=np.float64)
        np.multiply(cs[1 : prefix + 1], inv, out=out[:prefix])
    if n >= k:
        np.subtract(cs[k : n + 1], cs[0 : n - k + 1], out=out[k - 1 :])
        out[k - 1 :] *= 1.0 / k
    return out


def get_arys_move_average_05_15_30(ary) -> List[np.ndarray]:
    arr, cs, n = _prefix_sum_f64(ary)
    ma5 = arr.copy()
    ma15 = np.empty(n, dtype=np.float64)
    ma30 = np.empty(n, dtype=np.float64)
    inv_table = 1.0 / np.arange(1, min(14, n) + 1, dtype=np.float64) if n > 0 else None
    _write_shifted_ma_from_cs_row(
        cs, n, k=10, shift=5, out_row=ma15, inv_table=inv_table
    )
    _write_shifted_ma_from_cs_row(
        cs, n, k=15, shift=15, out_row=ma30, inv_table=inv_table
    )
    return [ma5, ma15, ma30]


def _write_shifted_ma_from_cs_row(
    cs: np.ndarray,
    n: int,
    k: int,
    shift: int,
    out_row: np.ndarray,
    inv_table: Optional[np.ndarray],
) -> None:
    """Fill contiguous ``out_row`` with ``moving_average(ary, k)`` shifted right by ``shift``."""
    if n == 0:
        return
    z_pad = min(shift, n)
    if z_pad > 0:
        out_row[:z_pad] = 0.0
    if z_pad >= n:
        return

    rem = n - shift
    prefix = min(k - 1, rem)
    dst_start = shift
    dst_prefix_end = shift + prefix
    if prefix > 0:
        np.multiply(
            cs[1 : prefix + 1],
            inv_table[:prefix],
            out=out_row[dst_start:dst_prefix_end],
        )

    if rem >= k:
        full_len = rem - k + 1
        dst_slice = out_row[dst_prefix_end : dst_prefix_end + full_len]
        np.subtract(cs[k : k + full_len], cs[0:full_len], out=dst_slice)
        dst_slice *= 1.0 / k


def get_week_factors_to_data(data) -> np.ndarray:
    px0 = np.asarray(data.px0, dtype=np.float64)
    vol = np.asarray(data.vol, dtype=np.float64)
    ap1 = np.asarray(data.ap1, dtype=np.float64)
    bp1 = np.asarray(data.bp1, dtype=np.float64)
    av1 = np.asarray(data.av1, dtype=np.float64)
    bv1 = np.asarray(data.bv1, dtype=np.float64)

    n = px0.shape[0]
    wol = vol + 1.0
    rate_av1 = av1 / wol
    rate_bv1 = bv1 / wol
    rate_sum = rate_av1 + rate_bv1

    press1 = ap1 * av1 - bp1 * bv1
    press1_px = press1 / (av1 + bv1 + 1.0)
    press1_pv = press1 / wol
    delta1_px = press1_px - px0

    amount0 = px0 * wol
    amount1 = press1_px * rate_sum
    amt_sum = amount1 + amount0
    weight_px = amt_sum / wol
    weight_vpx = amt_sum / (rate_sum + wol)

    # Write into row-major (36, n) so every factor and shifted MA operates on
    # contiguous L1/L2 cache lines, then transpose once to C-contiguous (n, 36).
    out_t = np.empty((36, n), dtype=np.float64)
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    inv_table = 1.0 / np.arange(1, min(14, n) + 1, dtype=np.float64) if n > 0 else None

    base_arrays = (
        px0,
        vol,
        rate_av1,
        rate_bv1,
        press1,
        press1_px,
        press1_pv,
        delta1_px,
        amount0,
        amount1,
        weight_px,
        weight_vpx,
    )
    for idx, ary in enumerate(base_arrays):
        r0 = idx * 3
        out_t[r0] = ary
        if n == 0:
            continue
        np.cumsum(ary, out=cs[1:])
        _write_shifted_ma_from_cs_row(
            cs, n, k=10, shift=5, out_row=out_t[r0 + 1], inv_table=inv_table
        )
        _write_shifted_ma_from_cs_row(
            cs, n, k=15, shift=15, out_row=out_t[r0 + 2], inv_table=inv_table
        )

    return np.ascontiguousarray(out_t.T)


"""env"""


class FutureTradingVecEnv:
    def __init__(
        self,
        num_envs=8,
        cost_pct=1e-4,
        max_position=64,
        max_holding=512,
        gpu_id=-1,
        data_path: Optional[str] = None,
        datas: Optional[List] = None,
    ):
        if data_path is None:
            data_path = os.path.join(DataDir, "cu_top1_2023-01-03_2023-03-07.csv")

        self.device = th.device(
            f"cuda:{gpu_id}" if (th.cuda.is_available() and (gpu_id >= 0)) else "cpu"
        )

        if datas is None:
            datas = self.load_datas_from_disk(data_path)
        else:
            datas = list(datas)
        if not datas:
            raise ValueError("FutureTradingVecEnv requires at least one data session.")

        self.datas = datas
        data = datas[0]
        assert isinstance(data.ins_id, str)
        assert isinstance(data.beg_ts, pd.Timestamp)
        assert isinstance(data.end_ts, pd.Timestamp)
        assert isinstance(data.px0, Ary)
        assert isinstance(data.vol, Ary)
        assert isinstance(data.ap1, Ary)
        assert isinstance(data.bp1, Ary)
        assert isinstance(data.av1, Ary)
        assert isinstance(data.bv1, Ary)
        assert isinstance(data.week_factors, Ary)
        self.data = data

        self.num_envs = num_envs
        self.cost_pct = cost_pct
        self.max_position = max_position
        self.max_holding = max_holding

        self.map_i_to_action = th.tensor((0, 1, 2, 4, -4, -2, -1), device=self.device)
        self._trunc_false = th.zeros(self.num_envs, dtype=th.bool, device=self.device)
        self._trunc_true = th.ones(self.num_envs, dtype=th.bool, device=self.device)

        # reset()
        self.px0 = None  # close price
        self.vol = None  # volume
        self._vol_src = None
        self._vol_ver = -1
        self._vol_lim = None
        self.fac = None  # factors
        self.t = None
        self.max_t = None
        self.asset = None
        self.cumulative_returns = 0

        self.amount = None
        self.position = None
        self.holding = None  # holding period

        # environment information
        self.env_name = "OptionStockEnv-v0"

        position_dim = 1
        holding_dim = 1
        factors_dim = data.week_factors.shape[1]
        self.state_dim = position_dim + holding_dim + factors_dim
        self.action_dim = len(self.map_i_to_action)
        self.if_discrete = True
        self.max_step = max(d.px0.shape[0] for d in datas)

    def reset(self):
        self.t = 0

        rd_i_data = rd.randint(len(self.datas))
        data = self.datas[rd_i_data]
        self.data = data
        cached_dev = getattr(data, "_tensor_device", None)
        if cached_dev != self.device:
            px0_t = th.as_tensor(data.px0, dtype=th.float32, device=self.device)
            vol_t = th.as_tensor(data.vol, dtype=th.float32, device=self.device)
            data._px0_t = px0_t
            data._vol_t = vol_t
            data._vol_lim_t = th.clamp((vol_t * 0.5).to(th.long), min=0)
            data._fac_t = th.as_tensor(
                data.week_factors, dtype=th.float32, device=self.device
            )
            data._tensor_device = self.device
        self.px0 = data._px0_t
        self.vol = data._vol_t
        self._vol_src = data._vol_t
        self._vol_ver = data._vol_t._version
        self._vol_lim = data._vol_lim_t
        self.fac = data._fac_t
        self.max_t = data.px0.shape[0] - 1
        if self.asset is None:
            self.asset = th.zeros(self.num_envs, dtype=th.float32, device=self.device)
            self.amount = th.zeros(self.num_envs, dtype=th.float32, device=self.device)
            self.position = th.zeros(
                self.num_envs, dtype=th.float32, device=self.device
            )
            self.holding = th.zeros(self.num_envs, dtype=th.float32, device=self.device)
        else:
            self.asset.zero_()
            self.amount.zero_()
            self.position.zero_()
            self.holding.zero_()

        obs = self.get_state()
        return obs, {}

    @staticmethod
    def load_datas_from_disk(data_path):
        # data_dir = DataDir
        # data_name = "cu_top1_2023-01-03_2023-03-07.csv"
        # data_path = f"{data_dir}/{data_name}"
        df_raw = pd.read_csv(data_path, parse_dates=["ExchangeTS"])
        dfs = split_df_by_time(df_raw, time_col="ExchangeTS")

        datas = [get_data_of_arys_from_df(df) for df in dfs]
        for data in datas:
            data.week_factors = get_week_factors_to_data(data)
        return datas

    def get_state(self):
        state = th.empty(
            (self.num_envs, self.state_dim), dtype=th.float32, device=self.device
        )
        state[:, 0] = self.position
        state[:, 1] = self.holding
        state[:, 2:] = self.fac[self.t]
        return state

    def step(self, action):
        self.t += 1
        close_price = self.px0[self.t]
        volume = self.vol[self.t]

        if not isinstance(action, th.Tensor):
            action = th.as_tensor(action, dtype=th.long, device=self.device)
        a0_int = self.map_i_to_action[action]

        pos = self.position

        # limit -trade_volume <= trade_action <= +trade_volume
        if self.vol is self._vol_src and self.vol._version == self._vol_ver:
            trade_volume = self._vol_lim[self.t]
        else:
            trade_volume = th.clamp((volume * 0.5).to(th.long), min=0)

        # Apply volume and position clamps in commuting order:
        # for pos in [-max_position, max_position], clamping a0 to [-V, V] and
        # (pos + a1) to [-M, M] yields the exact same executed trade as clamping
        # a0 to [-M - pos, M - pos] then [-V, V].
        a1_int = th.clamp(a0_int, -trade_volume, trade_volume)
        position = th.clamp(pos + a1_int, -self.max_position, self.max_position)

        # limit the trade_action when over max_holding
        holding_mask = self.holding > self.max_holding
        if self.device.type == "cpu":
            if holding_mask.any():
                position = th.where(
                    holding_mask,
                    pos + th.clamp(-pos, -trade_volume, trade_volume),
                    position,
                )
        else:
            position = th.where(
                holding_mask,
                pos + th.clamp(-pos, -trade_volume, trade_volume),
                position,
            )

        # limit position so trades flatten to 0 instead of flipping sign
        position = th.where((pos * position) < 0, 0.0, position)
        a1_exec = position - pos

        """update holding"""
        position_mask = position == 0
        self.holding.masked_fill_(position_mask, 0.0).add_(1.0)

        """trade: update amount asset (commission scales with traded notional)"""
        amount = self.amount - a1_exec * close_price
        amount.sub_(a1_exec.abs() * (close_price * self.cost_pct))
        asset = amount + position * close_price

        """get reward"""
        reward = asset - self.asset

        self.position = position
        self.amount = amount
        self.asset = asset

        done = self.t >= self.max_t
        if done:
            state, info = self.reset()
        else:
            state, info = self.get_state(), {}

        terminal = position_mask  # position == 0
        truncate = self._trunc_true if done else self._trunc_false
        return state, reward, terminal, truncate, info


def run():
    num_envs = 16
    gpu_id = -1

    env = FutureTradingVecEnv(num_envs=num_envs, gpu_id=gpu_id)

    device = env.device
    max_step = env.max_step
    state_dim = env.state_dim
    action_dim = env.action_dim

    state, info = env.reset()
    assert state.shape == (num_envs, state_dim)

    cumulative_reward = th.zeros_like(env.amount)
    for t in range(max_step):
        action = th.randint(action_dim, size=(num_envs,), device=device)
        state, reward, terminal, truncate, info = env.step(action)

        cumulative_reward += reward

    print(cumulative_reward.detach().cpu().numpy().round(3))


if __name__ == "__main__":
    run()
