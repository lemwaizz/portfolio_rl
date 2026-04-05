"""
custom_env.py
Custom Gymnasium environment: Portfolio Management
Assets : Apple (AAPL), Microsoft (MSFT), Google (GOOGL)
Market : NASDAQ / S&P 500

Observation space — 17 features:
    [0:3]   Normalised prices         (price[t] / price[0])
    [3:6]   1-day returns             (price[t]/price[t-1] - 1)
    [6:9]   5-day momentum            (price[t]/price[t-5] - 1)
    [9:12]  10-day rolling volatility (std of last 10 daily returns)
    [12:15] Current portfolio weights (sum to 1.0)
    [15]    Cash ratio                (uninvested cash / total value)
    [16]    Last-step portfolio return

Action space — 9 discrete actions:
    0  Buy  AAPL  (+15% of portfolio)
    1  Buy  MSFT  (+15% of portfolio)
    2  Buy  GOOGL (+15% of portfolio)
    3  Sell AAPL  (-15% of portfolio)
    4  Sell MSFT  (-15% of portfolio)
    5  Sell GOOGL (-15% of portfolio)
    6  Rebalance  (equal-weight: 33.3% each)
    7  Concentrate (put 60% in best performer last 5 days)
    8  Hold        (no change)

Reward:
    portfolio_return
    - TRANSACTION_COST  * |trade_amount|
    - VOLATILITY_PENALTY * rolling_portfolio_std
    + DIVERSITY_BONUS   * weight_entropy
    - HOLD_PENALTY      (if holding >20 consecutive steps)
    - 50.0              (terminal drawdown penalty)

Terminal conditions:
    terminated : portfolio drawdown >= MAX_DRAWDOWN (50%)
    truncated  : episode_length steps elapsed (default 252)

Edge cases explicitly handled:
    - Weight concentration (action 7 forces a concentrated bet)
    - All-cash scenario (weights can reach 0 via repeated sells)
    - Max position sizing (weights capped at 0.90 per asset)
    - Regime change detection (5d momentum used as signal)
"""

import os
import gymnasium as gym
import numpy as np
from gymnasium import spaces


class PortfolioManagementEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    # Constants
    N_ASSETS           = 3
    ASSET_NAMES        = ["AAPL", "MSFT", "GOOGL"]
    ASSET_FULL_NAMES   = ["Apple Inc.", "Microsoft Corp.", "Alphabet Inc."]
    INITIAL_CAPITAL    = 10_000.0
    TRANSACTION_COST   = 0.001      # 0.1% per trade (realistic brokerage)
    VOLATILITY_PENALTY = 0.05       # low — allows trading without excessive penalty
    #DIVERSITY_BONUS    = 0.003      # rewards balanced weights
    HOLD_PENALTY       = 0.002      # fires after 20 consecutive holds
    MAX_DRAWDOWN       = 0.50       # 50% loss → episode ends
    TRADE_FRACTION     = 0.15       # each buy/sell moves 15% of portfolio
    MAX_WEIGHT         = 0.90       # single asset position cap

    def __init__(self, price_data=None, render_mode=None, episode_length=252):
        super().__init__()

        self.render_mode    = render_mode
        self.episode_length = episode_length

        # Load price data — real data preferred, synthetic fallback
        if price_data is not None:
            self.price_data = np.array(price_data, dtype=np.float32)
        elif os.path.exists("data/prices.npy"):
            self.price_data = np.load("data/prices.npy")
            print(f"[Env] Loaded real data: {self.price_data.shape} "
                  f"({self.price_data.shape[0]} trading days)")
        else:
            print("[Env] data/prices.npy not found — using synthetic data")
            self.price_data = self._generate_synthetic_data(800)

        self.n_steps = len(self.price_data)

        # Observation: 17 features
        obs_dim = self.N_ASSETS * 5 + 2   # prices + 1d + 5d + 10d_vol + weights + cash + port_ret
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(obs_dim,), dtype=np.float32
        )

        # 9 discrete actions
        self.action_space = spaces.Discrete(9)

        # State variables — reset in reset()
        self.current_step         = 0
        self.portfolio_value      = self.INITIAL_CAPITAL
        self.prev_portfolio_value = self.INITIAL_CAPITAL
        self.weights              = np.ones(self.N_ASSETS, dtype=np.float32) / self.N_ASSETS
        self.cash                 = 0.0
        self.value_history        = []
        self.reward_history       = []
        self.action_history       = []
        self.renderer             = None

    # Gym API

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Random start prevents memorising one trajectory
        max_start = max(15, self.n_steps - self.episode_length - 10)
        self.current_step = int(self.np_random.integers(10, max_start))

        self.portfolio_value      = self.INITIAL_CAPITAL
        self.prev_portfolio_value = self.INITIAL_CAPITAL
        self.weights              = np.ones(self.N_ASSETS, dtype=np.float32) / self.N_ASSETS
        self.cash                 = 0.0
        self.value_history        = [self.INITIAL_CAPITAL]
        self.reward_history       = []
        self.action_history       = []

        if self.render_mode == "human":
            self._render_frame()

        return self._get_obs(), self._get_info()

    def step(self, action):
        assert self.action_space.contains(action), f"Invalid action {action}"

        self.prev_portfolio_value = self.portfolio_value
        transaction_cost = 0.0

        # Execute action
        if action < 3:
            # Buy asset i — increase weight by TRADE_FRACTION
            i = action
            buy_amount       = self.portfolio_value * self.TRADE_FRACTION
            self.weights[i]  = min(self.MAX_WEIGHT, self.weights[i] + self.TRADE_FRACTION)
            self._normalize_weights()
            transaction_cost = buy_amount * self.TRANSACTION_COST

        elif action < 6:
            # Sell asset i — decrease weight by TRADE_FRACTION
            i = action - 3
            sell_amount      = self.portfolio_value * self.weights[i]
            transaction_cost = sell_amount * self.TRANSACTION_COST
            self.weights[i]  = max(0.0, self.weights[i] - self.TRADE_FRACTION)
            self._normalize_weights()

        elif action == 6:
            # Rebalance to equal weights — forces diversification (edge case)
            old_weights      = self.weights.copy()
            self.weights     = np.ones(self.N_ASSETS, dtype=np.float32) / self.N_ASSETS
            trade_magnitude  = np.abs(self.weights - old_weights).sum()
            transaction_cost = self.portfolio_value * trade_magnitude * self.TRANSACTION_COST

        elif action == 7:
            # Concentrate — put MAX_WEIGHT in the best 5-day momentum asset (edge case)
            t      = min(self.current_step, self.n_steps - 1)
            t5     = max(0, t - 5)
            mom    = self.price_data[t] / (self.price_data[t5] + 1e-8) - 1
            best_i = int(np.argmax(mom))
            old_weights      = self.weights.copy()
            self.weights     = np.ones(self.N_ASSETS, dtype=np.float32) * \
                               ((1.0 - self.MAX_WEIGHT) / (self.N_ASSETS - 1))
            self.weights[best_i] = self.MAX_WEIGHT
            trade_magnitude  = np.abs(self.weights - old_weights).sum()
            transaction_cost = self.portfolio_value * trade_magnitude * self.TRANSACTION_COST

        # action == 8: Hold — no trade

        # Advance time
        self.current_step += 1
        price_returns     = self._get_price_returns()
        port_return       = float(np.dot(self.weights, price_returns))
        self.portfolio_value *= (1.0 + port_return)
        self.portfolio_value -= transaction_cost
        self.portfolio_value  = max(self.portfolio_value, 0.01)

        #Reward
        reward = self._compute_reward(port_return, transaction_cost, action)

        # Terminal conditions
        terminated = False
        truncated  = False

        drawdown = (self.INITIAL_CAPITAL - self.portfolio_value) / self.INITIAL_CAPITAL
        if drawdown >= self.MAX_DRAWDOWN:
            terminated = True
            reward    -= 50.0

        if len(self.value_history) >= self.episode_length:
            truncated = True
        if self.current_step >= self.n_steps - 1:
            truncated = True

        # Record 
        self.value_history.append(round(self.portfolio_value, 2))
        self.reward_history.append(round(reward, 6))
        self.action_history.append(int(action))

        info = self._get_info()
        info["transaction_cost"] = round(transaction_cost, 6)
        info["portfolio_return"] = round(port_return, 6)

        if self.render_mode == "human":
            self._render_frame()

        return self._get_obs(), reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "rgb_array":
            return self._render_frame()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    # Observation
    def _get_obs(self):
        t     = min(self.current_step, self.n_steps - 1)
        t1    = max(0, t - 1)
        t5    = max(0, t - 5)
        t10   = max(0, t - 10)

        prices      = self.price_data[t]
        prices_norm = prices / (self.price_data[0] + 1e-8)

        prev_p  = self.price_data[t1]
        ret_1d  = (prices - prev_p) / (prev_p + 1e-8)

        p5      = self.price_data[t5]
        mom_5d  = (prices - p5) / (p5 + 1e-8)

        window  = self.price_data[t10:t + 1]
        if len(window) > 1:
            pct = np.diff(window, axis=0) / (window[:-1] + 1e-8)
            vol = pct.std(axis=0).astype(np.float32)
        else:
            vol = np.zeros(self.N_ASSETS, dtype=np.float32)

        port_ret = (self.portfolio_value - self.prev_portfolio_value) / \
                   (self.prev_portfolio_value + 1e-8)
        cash_rat = np.array([self.cash / (self.portfolio_value + 1e-8)], dtype=np.float32)

        obs = np.concatenate([
            prices_norm.astype(np.float32),
            ret_1d.astype(np.float32),
            mom_5d.astype(np.float32),
            vol,
            self.weights.copy(),
            cash_rat,
            np.array([port_ret], dtype=np.float32),
        ])
        return obs.astype(np.float32)
    
    # Reward

    def _compute_reward(self, port_return, transaction_cost, action):
        # Primary signal: risk-adjusted portfolio return
        # Rolling volatility of last 10 rewards
        if len(self.reward_history) >= 10:
            vol = float(np.std(self.reward_history[-10:]))
        else:
            vol = 0.0

        reward = port_return - self.TRANSACTION_COST * transaction_cost \
                - self.VOLATILITY_PENALTY * vol

        # Penalty for ANY action repeated more than 15 times in a row 
        # This prevents collapse to any single action — Hold, Rebalance, etc.
        if len(self.action_history) >= 15:
            last_15 = self.action_history[-15:]
            if len(set(last_15)) == 1:   # all identical
                reward -= 0.005

        # Bonus for using diverse actions across recent history 
        # Rewards the agent for exploring different actions, not weight entropy
        if len(self.action_history) >= 20:
            last_20      = self.action_history[-20:]
            unique_ratio = len(set(last_20)) / 9.0   # 9 possible actions
            reward      += 0.003 * unique_ratio

        return float(reward)

    # Helpers

    def _get_info(self):
        return {
            "portfolio_value": round(self.portfolio_value, 2),
            "total_return":    round((self.portfolio_value / self.INITIAL_CAPITAL - 1) * 100, 4),
            "weights":         self.weights.tolist(),
            "step":            self.current_step,
            "episode_length":  len(self.value_history),
        }

    def _get_price_returns(self):
        t    = min(self.current_step, self.n_steps - 1)
        t1   = max(0, t - 1)
        curr = self.price_data[t]
        prev = self.price_data[t1]
        return ((curr - prev) / (prev + 1e-8)).astype(np.float32)

    def _normalize_weights(self):
        total = self.weights.sum()
        if total > 1e-8:
            self.weights = (self.weights / total).astype(np.float32)
        else:
            self.weights = np.ones(self.N_ASSETS, dtype=np.float32) / self.N_ASSETS

    def _generate_synthetic_data(self, n):
        np.random.seed(42)
        prices    = np.zeros((n, self.N_ASSETS), dtype=np.float32)
        prices[0] = [150.0, 250.0, 100.0]
        drifts    = [0.0004, 0.0005,  0.0003]
        vols      = [0.015,  0.014,   0.016]
        for t in range(1, n):
            for i in range(self.N_ASSETS):
                shock       = np.random.normal(0, 1)
                prices[t,i] = max(prices[t-1,i] * np.exp(drifts[i] + vols[i]*shock), 0.01)
        return prices

    def _render_frame(self):
        if self.renderer is None:
            from environment.rendering import PortfolioRenderer
            self.renderer = PortfolioRenderer(self)
        self.renderer.render()