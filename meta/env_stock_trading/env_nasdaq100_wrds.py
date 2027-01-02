import os

import gym
import numpy as np
from numpy import random as rd

gym.logger.set_level(
    40
)  # Block warning: 'WARN: Box bound precision lowered by casting to float32'


class StockEnvNAS100:
    _DEFAULT_BEG_I = 0
    _DEFAULT_MID_I = 211210
    _DEFAULT_END_I = 422420
    _DEFAULT_TRADE_END_I = 528026

    def __init__(
        self,
        cwd="./data/nas100",
        price_ary=None,
        tech_ary=None,
        turbulence_ary=None,
        gamma=0.999,
        turbulence_thresh=30,
        min_stock_rate=0.1,
        max_stock=1e2,
        initial_capital=1e6,
        buy_cost_pct=1e-3,
        sell_cost_pct=1e-3,
        data_gap=4,
        reward_scaling=2**-11,
        ticker_list=None,
        tech_indicator_list=None,
        initial_stocks=None,
        if_eval=False,
        if_trade=False,
    ):
        self.min_stock_rate = min_stock_rate
        beg_i, mid_i, end_i = (
            self._DEFAULT_BEG_I,
            self._DEFAULT_MID_I,
            self._DEFAULT_END_I,
        )

        i0, i1 = (beg_i, mid_i) if if_eval else (mid_i, end_i)
        if cwd is not None:
            raw_arrays = self.load_data(cwd)
            if not if_trade:
                data_arrays = [ary[i0:i1:data_gap] for ary in raw_arrays]
            else:
                data_arrays = [
                    ary[end_i : self._DEFAULT_TRADE_END_I : data_gap]
                    for ary in raw_arrays
                ]
        else:
            raw_arrays = (price_ary, tech_ary, turbulence_ary)
            min_len = min(len(ary) for ary in raw_arrays)
            if min_len >= self._DEFAULT_TRADE_END_I:
                if not if_trade:
                    data_arrays = [ary[i0:i1:data_gap] for ary in raw_arrays]
                else:
                    data_arrays = [
                        ary[end_i : self._DEFAULT_TRADE_END_I : data_gap]
                        for ary in raw_arrays
                    ]
            else:
                data_arrays = [ary[0:min_len:data_gap] for ary in raw_arrays]

        self.price_ary, self.tech_ary, turbulence_ary = data_arrays
        self.price_ary = np.asarray(self.price_ary)
        self.tech_ary = np.asarray(self.tech_ary) * (2**-7)
        self._valid_price_ary = self.price_ary > 0
        self.turbulence_bool = (turbulence_ary > turbulence_thresh).astype(np.float32)
        self.turbulence_ary = (
            self.sigmoid_sign(turbulence_ary, turbulence_thresh) * 2**-5
        ).astype(np.float32)

        stock_dim = self.price_ary.shape[1]
        self.gamma = gamma
        self.max_stock = max_stock
        self.min_action = int(self.max_stock * self.min_stock_rate)
        self.buy_cost_pct = buy_cost_pct
        self.sell_cost_pct = sell_cost_pct
        self._buy_cost_mult = 1.0 + buy_cost_pct
        self._sell_cost_mult = 1.0 - sell_cost_pct
        self.reward_scaling = reward_scaling
        self.initial_capital = initial_capital
        self.initial_stocks = (
            np.zeros(stock_dim, dtype=np.float32)
            if initial_stocks is None
            else np.array(initial_stocks, dtype=np.float32, copy=True)
        )

        # reset()
        self.day = None
        self.amount = None
        self.stocks = None
        self.total_asset = None
        self.gamma_reward = None
        self.initial_total_asset = None

        # environment information
        self.env_name = "StockEnvNAS"
        self.state_dim = 1 + 2 + 3 * stock_dim + self.tech_ary.shape[1]
        self.stocks_cd = None
        self.action_dim = stock_dim
        self.max_step = self.price_ary.shape[0] - 1
        self.if_discrete = False
        self.target_return = 2.2
        self.episode_return = 0.0
        self._state_scale = np.float32(2**-6)
        self._state_dtype = np.result_type(
            self.price_ary.dtype, self.tech_ary.dtype, np.float32
        )

    def reset(self):
        self.day = 0
        price = self.price_ary[self.day]

        self.stocks = (
            self.initial_stocks + rd.randint(0, 64, size=self.initial_stocks.shape)
        ).astype(np.float32)
        self.stocks_cd = np.zeros_like(self.stocks)
        holdings_val = float(
            np.dot(
                self.stocks.astype(np.float64),
                price.astype(np.float64, copy=False),
            )
        )
        self.amount = (
            float(self.initial_capital * rd.uniform(0.95, 1.05)) - holdings_val
        )

        self.total_asset = self.amount + holdings_val
        self.initial_total_asset = self.total_asset
        self.gamma_reward = 0.0
        self.episode_return = 0.0
        return self.get_state(price)

    def step(self, actions):
        actions = np.asarray(np.asarray(actions) * self.max_stock, dtype=np.int64)

        self.day += 1
        price = self.price_ary[self.day]
        self.stocks_cd += 1.0

        if self.turbulence_bool[self.day] == 0:
            stocks = self.stocks
            stocks_cd = self.stocks_cd
            amount = self.amount
            min_action = self.min_action
            neg_thresh = -min_action
            buy_cost_mult = self._buy_cost_mult
            sell_cost_mult = self._sell_cost_mult
            valid_price = self._valid_price_ary[self.day]

            tradeable = (actions < neg_thresh) | (actions > min_action)
            if valid_price.all():
                active = np.flatnonzero(tradeable)
            elif valid_price.any():
                active = np.flatnonzero(tradeable & valid_price)
            else:
                active = np.empty(0, dtype=np.intp)

            if active.size:
                act_sel = actions[active]
                is_sell = act_sel < 0
                if is_sell.any():
                    sell_idx = active[is_sell]
                    sell_shares = np.minimum(
                        stocks[sell_idx], (-act_sel[is_sell]).astype(np.float32)
                    )
                    pos_sell = sell_shares > 0.0
                    if pos_sell.any():
                        s_idx = sell_idx[pos_sell]
                        s_qty = sell_shares[pos_sell]
                        stocks[s_idx] -= s_qty
                        amount += (
                            float(
                                np.dot(
                                    price[s_idx].astype(np.float64),
                                    s_qty.astype(np.float64),
                                )
                            )
                            * sell_cost_mult
                        )
                        stocks_cd[s_idx] = 0.0

                is_buy = ~is_sell
                if is_buy.any() and amount > 0.0:
                    buy_idx = active[is_buy]
                    buy_req = act_sel[is_buy]
                    unit_costs = price[buy_idx].astype(np.float64) * buy_cost_mult
                    valid_uc = unit_costs > 0.0
                    if valid_uc.all():
                        upper_q = np.minimum(
                            np.floor(amount / unit_costs + 1e-12), buy_req
                        )
                        upper_q = np.where(
                            upper_q * unit_costs > amount, upper_q - 1.0, upper_q
                        )
                        upper_q = np.maximum(upper_q, 0.0)
                        if float(np.dot(upper_q, unit_costs)) * (1.0 + 1e-12) <= amount:
                            pos_buy = upper_q > 0.0
                            if pos_buy.any():
                                b_idx = buy_idx[pos_buy]
                                b_qty = upper_q[pos_buy].astype(np.float32)
                                stocks[b_idx] += b_qty
                                amount -= float(
                                    np.dot(unit_costs[pos_buy], upper_q[pos_buy])
                                )
                                stocks_cd[b_idx] = 0.0
                        else:
                            uc_list = unit_costs.tolist()
                            req_list = buy_req.tolist()
                            bi_list = []
                            bq_list = []
                            for k, idx in enumerate(buy_idx.tolist()):
                                u_cost = uc_list[k]
                                buy_num = min(int(amount // u_cost), req_list[k])
                                while buy_num > 0 and buy_num * u_cost > amount:
                                    buy_num -= 1
                                if buy_num > 0:
                                    amount -= u_cost * buy_num
                                    bi_list.append(idx)
                                    bq_list.append(buy_num)
                            if bi_list:
                                stocks[bi_list] += np.asarray(bq_list, dtype=np.float32)
                                stocks_cd[bi_list] = 0.0
                    else:
                        uc_list = unit_costs.tolist()
                        req_list = buy_req.tolist()
                        bi_list = []
                        bq_list = []
                        for k, idx in enumerate(buy_idx.tolist()):
                            u_cost = uc_list[k]
                            if u_cost <= 0.0:
                                continue
                            buy_num = min(int(amount // u_cost), req_list[k])
                            while buy_num > 0 and buy_num * u_cost > amount:
                                buy_num -= 1
                            if buy_num > 0:
                                amount -= u_cost * buy_num
                                bi_list.append(idx)
                                bq_list.append(buy_num)
                        if bi_list:
                            stocks[bi_list] += np.asarray(bq_list, dtype=np.float32)
                            stocks_cd[bi_list] = 0.0

            self.amount = amount
        else:  # sell all valid-priced holdings when turbulence triggers
            valid_price = self._valid_price_ary[self.day]
            if valid_price.all():
                if np.any(self.stocks > 0.0):
                    holdings_val = float(
                        np.dot(
                            self.stocks.astype(np.float64),
                            price.astype(np.float64, copy=False),
                        )
                    )
                    self.amount += holdings_val * self._sell_cost_mult
                    self.stocks[:] = 0.0
                self.stocks_cd[:] = 0.0
            elif np.any(valid_price):
                vp_stocks = self.stocks[valid_price]
                if np.any(vp_stocks > 0.0):
                    holdings_val = float(
                        np.dot(
                            vp_stocks.astype(np.float64),
                            price[valid_price].astype(np.float64, copy=False),
                        )
                    )
                    self.amount += holdings_val * self._sell_cost_mult
                    self.stocks[valid_price] = 0.0
                self.stocks_cd[valid_price] = 0.0

        state = self.get_state(price)
        total_asset = self.amount + float(
            np.dot(
                self.stocks.astype(np.float64),
                price.astype(np.float64, copy=False),
            )
        )
        reward = (total_asset - self.total_asset) * self.reward_scaling
        self.total_asset = total_asset

        self.gamma_reward = self.gamma_reward * self.gamma + reward
        done = self.day == self.max_step
        if done:
            reward = self.gamma_reward
            self.episode_return = (
                total_asset / self.initial_total_asset
                if self.initial_total_asset != 0
                else 0.0
            )

        return state, reward, done, dict()

    def get_state(self, price):
        price_arr = np.asarray(price)
        state_dtype = np.result_type(price_arr.dtype, self._state_dtype)
        state = np.empty(self.state_dim, dtype=state_dtype)
        stock_dim = self.action_dim
        scale = self._state_scale

        state[0] = max(self.amount, 1e4) * (2**-12)
        state[1] = self.turbulence_ary[self.day]
        state[2] = self.turbulence_bool[self.day]
        np.multiply(price_arr, scale, out=state[3 : 3 + stock_dim])
        np.multiply(self.stocks, scale, out=state[3 + stock_dim : 3 + 2 * stock_dim])
        state[3 + 2 * stock_dim : 3 + 3 * stock_dim] = self.stocks_cd
        state[3 + 3 * stock_dim :] = self.tech_ary[self.day]
        return state

    def load_data(self, cwd):
        data_path_price_array = f"{cwd}/price_ary.npy"
        data_path_tech_array = f"{cwd}/tech_ary.npy"
        data_path_turb_array = f"{cwd}/turb_ary.npy"

        if not os.path.exists(data_path_price_array):
            raise FileNotFoundError(
                f"Missing required price array file: {data_path_price_array}"
            )
        if not os.path.exists(data_path_tech_array):
            raise FileNotFoundError(
                f"Missing required tech array file: {data_path_tech_array}"
            )

        turbulence_ary = np.load(
            data_path_turb_array
        )  # turbulence_ary.shape = (1358, ). std, min, max = 3, 0, 65.2
        turbulence_ary = turbulence_ary.repeat(390)  # 13580*390 = 529620
        turbulence_ary = turbulence_ary[-528026:]  # 15926 + 528026 = 528026

        price_ary = np.load(data_path_price_array).astype(np.float32)
        tech_ary = np.load(data_path_tech_array).astype(np.float32)

        return price_ary, tech_ary, turbulence_ary

    def draw_cumulative_return(self, args, _torch) -> list:
        state_dim = self.state_dim
        action_dim = self.action_dim

        agent = args.agent
        net_dim = args.net_dim
        cwd = args.cwd

        agent.init(net_dim, state_dim, action_dim)
        agent.save_load_model(cwd=cwd, if_save=False)
        act = agent.act
        device = agent.device

        state = self.reset()
        episode_returns = [0.0] * self.max_step
        with _torch.no_grad():
            for i in range(self.max_step):
                s_tensor = _torch.from_numpy(state).unsqueeze(0).to(device)
                a_tensor = act(s_tensor)
                action = a_tensor.detach().cpu().numpy()[0]
                state, reward, done, _ = self.step(action)
                episode_returns[i] = self.total_asset / self.initial_total_asset
                if done:
                    break

        import matplotlib.pyplot as plt

        plt.plot(episode_returns)
        plt.grid()
        plt.title("cumulative return")
        plt.xlabel("day")
        plt.ylabel("multiple of initial_account")
        plt.savefig(f"{cwd}/cumulative_return.jpg")
        plt.close()
        print(f"| draw_cumulative_return: save in {cwd}/cumulative_return.jpg")
        return episode_returns

    @staticmethod
    def sigmoid_sign(ary, thresh):
        if np.isscalar(ary) and np.isscalar(thresh):
            if thresh == 0:
                return 0.0
            z = float(ary) / float(thresh) * np.e
            if np.isnan(z):
                return float("nan")
            exp_neg_abs = float(np.exp(-abs(z)))
            mag = 1.0 / (1.0 + exp_neg_abs) - 0.5
            return (mag if z >= 0 else -mag) * thresh

        if thresh == 0:
            return np.zeros_like(ary, dtype=np.float64)

        z = np.asarray(ary, dtype=np.float64) * (np.e / thresh)
        exp_neg_abs = np.exp(-np.abs(z))
        mag = 1.0 / (1.0 + exp_neg_abs) - 0.5
        return np.copysign(mag, z) * thresh
