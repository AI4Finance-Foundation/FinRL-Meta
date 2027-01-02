import math

import numpy as np


class CryptoEnv:  # custom env
    def __init__(
        self,
        config,
        lookback=1,
        initial_capital=1e6,
        buy_cost_pct=1e-3,
        sell_cost_pct=1e-3,
        gamma=0.99,
    ):
        self.lookback = lookback
        self.initial_total_asset = initial_capital
        self.initial_cash = initial_capital
        self.buy_cost_pct = buy_cost_pct
        self.sell_cost_pct = sell_cost_pct
        self.max_stock = 1
        self.gamma = gamma
        self.price_array = config["price_array"]
        self.tech_array = config["tech_array"]
        self._generate_action_normalizer()
        self.crypto_num = self.price_array.shape[1]
        self.max_step = self.price_array.shape[0] - 1

        # reset
        self.time = lookback - 1
        self.cash = self.initial_cash
        self.current_price = self.price_array[self.time]
        self.current_tech = self.tech_array[self.time]
        self.stocks = np.zeros(self.crypto_num, dtype=np.float64)

        self.total_asset = self.cash + (self.stocks * self.price_array[self.time]).sum()
        self.episode_return = 0.0
        self.gamma_return = 0.0
        self.cumu_return = 1.0

        """env information"""
        self.env_name = "MulticryptoEnv"
        self.state_dim = (
            1 + self.price_array.shape[1] + self.tech_array.shape[1] * lookback
        )
        self.action_dim = self.price_array.shape[1]
        self.if_discrete = False
        self.target_return = 10

    def reset(self) -> np.ndarray:
        self.time = self.lookback - 1
        self.current_price = self.price_array[self.time]
        self.current_tech = self.tech_array[self.time]
        self.cash = self.initial_cash  # reset()
        self.stocks = np.zeros(self.crypto_num, dtype=np.float64)
        self.total_asset = self.cash + (self.stocks * self.price_array[self.time]).sum()
        self.episode_return = 0.0
        self.gamma_return = 0.0
        self.cumu_return = 1.0

        return self.get_state()

    def step(self, actions) -> (np.ndarray, float, bool, None):
        self.time += 1

        price = self.price_array[self.time]
        scaled_actions = np.asarray(actions, dtype=np.float64) * self.action_norm_vector

        for index in np.where(scaled_actions < 0)[0]:  # sell_index:
            if price[index] > 0:  # Sell only if current asset is > 0
                sell_num_shares = min(self.stocks[index], -scaled_actions[index])
                self.stocks[index] -= sell_num_shares
                self.cash += price[index] * sell_num_shares * (1 - self.sell_cost_pct)

        for index in np.where(scaled_actions > 0)[0]:  # buy_index:
            if (
                price[index] > 0 and self.cash > 0
            ):  # Buy only if the price is > 0 (no missing data in this particular date)
                unit_cost = price[index] * (1 + self.buy_cost_pct)
                max_affordable = self.cash / unit_cost
                buy_num_shares = min(max_affordable, scaled_actions[index])
                if (
                    buy_num_shares > 0
                    and price[index] * buy_num_shares * (1 + self.buy_cost_pct)
                    > self.cash
                ):
                    buy_num_shares = max(0.0, max_affordable * (1.0 - 1e-12))
                if buy_num_shares > 0:
                    self.stocks[index] += buy_num_shares
                    self.cash = max(
                        0.0,
                        self.cash
                        - price[index] * buy_num_shares * (1 + self.buy_cost_pct),
                    )

        """update time"""
        done = self.time >= self.max_step
        state = self.get_state()
        next_total_asset = self.cash + (self.stocks * self.price_array[self.time]).sum()
        reward = (next_total_asset - self.total_asset) * 2**-16
        self.total_asset = next_total_asset
        self.gamma_return = self.gamma_return * self.gamma + reward
        self.cumu_return = self.total_asset / self.initial_cash
        if done:
            reward = self.gamma_return
            self.episode_return = self.total_asset / self.initial_cash
        return state, reward, done, None

    def get_state(self):
        state = np.hstack((self.cash * 2**-18, self.stocks * 2**-3))
        for i in range(self.lookback):
            tech_i = self.tech_array[self.time - i]
            normalized_tech_i = tech_i * 2**-15
            state = np.hstack((state, normalized_tech_i)).astype(np.float32)
        return state

    def close(self):
        pass

    def _generate_action_normalizer(self):
        # normalize action to adjust for large price differences in cryptocurrencies
        action_norm_vector = []
        price_0 = self.price_array[0]  # Use row 0 prices to normalize
        for price in price_0:
            if price > 0:
                x = math.floor(math.log(price, 10))  # the order of magnitude
                action_norm_vector.append(1 / ((10) ** x))
            else:
                action_norm_vector.append(1.0)

        action_norm_vector = (
            np.asarray(action_norm_vector) * 10000
        )  # roughly control the maximum transaction amount for each action
        self.action_norm_vector = np.asarray(action_norm_vector)
