"""Batched hedging environment for the PPO hedger (Strategy 3).

One episode = one option lifetime on one GBM path, N = 63 daily steps.
The environment runs a whole batch of paths in lock-step with numpy.

State s_i (6 features, all scaled to O(1)):
    tau_i / T,  ln(S_i/K) / (sigma sqrt T),  ln(S_i/H) / (sigma sqrt T),
    I_i (barrier hit so far),  Delta_{i-1},  Delta^analytical_i

Action a_i in [-1, 1] (residual correction to the analytical Delta):
    Delta_i = clip(Delta^analytical_i + beta * a_i, Delta_min, Delta_max)

Reward of step i (cost of the action charged in the same step):
    R_i = Delta_i (S_{i+1} - S_i) + (e^{r dt} - 1) D_i - (V_{i+1} - V_i) - c_i
          [- k |Delta_{N-1}| S_N on the last step: liquidation]
    shaped reward = R_i - kappa/2 * R_i^2

V_i is the model value of the liability (Reiner--Rubinstein before knock-in,
Black--Scholes put after) and V_N is the realised payoff. Because
premium = V_0, sum_i R_i equals the terminal P&L of hedging/portfolio.py
exactly, so the PPO hedger is scored with the same accounting as
Strategies 1 and 2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

from stock_simulation.geometric_brownian_motion import simulate_gbm


OBS_DIM = 6


# ----------------------------------------------------------------------------
# Vectorised closed forms (same formulas as pricing/analytical.py, array input)
# ----------------------------------------------------------------------------

def bs_put_vec(S, K, tau, r, sigma):
    sqrt_tau = np.sqrt(tau)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * tau) / (sigma * sqrt_tau)
    d2 = d1 - sigma * sqrt_tau
    return K * np.exp(-r * tau) * ndtr(-d2) - S * ndtr(-d1)


def bs_put_delta_vec(S, K, tau, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * tau) / (sigma * np.sqrt(tau))
    return ndtr(d1) - 1.0


def rr_dip_vec(S, K, H, tau, r, sigma):
    """Reiner--Rubinstein down-and-in put for S > H, H < K (continuous monitoring)."""
    mu0 = (r - 0.5 * sigma**2) / sigma**2
    v = sigma * np.sqrt(tau)
    x2 = np.log(S / H) / v + (1 + mu0) * v
    y1 = np.log(H**2 / (S * K)) / v + (1 + mu0) * v
    y2 = np.log(H / S) / v + (1 + mu0) * v
    disc = np.exp(-r * tau)
    hs = H / S
    a = S * hs ** (2 * (mu0 + 1))
    b = K * disc * hs ** (2 * mu0)
    term0 = K * disc * ndtr(-x2 + v) - S * ndtr(-x2)
    term_y2 = a * ndtr(y2) - b * ndtr(y2 - v)
    term_y1 = a * ndtr(y1) - b * ndtr(y1 - v)
    return term0 - term_y2 + term_y1


def price_dip_vec(S, K, H, tau, r, sigma, hit):
    """DIP value: vanilla put if hit or S <= H, Reiner--Rubinstein otherwise."""
    S = np.asarray(S, dtype=float)
    hit = np.broadcast_to(np.asarray(hit, dtype=bool), S.shape)
    tau = np.broadcast_to(np.asarray(tau, dtype=float), S.shape)
    out = bs_put_vec(S, K, tau, r, sigma)
    live = ~hit & (S > H)
    if live.any():
        out = out.copy()
        out[live] = rr_dip_vec(S[live], K, H, tau[live], r, sigma)
    return out


def analytical_delta_vec(S, K, H, tau, r, sigma, hit, bump_relative=1e-4):
    """Same rule as hedging/analytical_delta.py: central FD of the closed form
    before knock-in, Black--Scholes put Delta after."""
    S = np.asarray(S, dtype=float)
    hit = np.broadcast_to(np.asarray(hit, dtype=bool), S.shape)
    tau = np.broadcast_to(np.asarray(tau, dtype=float), S.shape)
    delta = bs_put_delta_vec(S, K, tau, r, sigma)
    live = ~hit
    if live.any():
        s, t = S[live], tau[live]
        h = bump_relative * s
        up = price_dip_vec(s + h, K, H, t, r, sigma, False)
        down = price_dip_vec(s - h, K, H, t, r, sigma, False)
        delta = delta.copy()
        delta[live] = (up - down) / (2.0 * h)
    return delta


# ----------------------------------------------------------------------------
# Market data for a batch of paths (precomputed once per batch)
# ----------------------------------------------------------------------------

@dataclass
class MarketParams:
    S0: float
    K: float
    H: float
    T: float
    steps: int
    r: float
    mu: float
    sigma_true: float     # volatility of the simulated paths
    sigma_model: float    # volatility used by the hedger's model (premium, V, Delta)
    bump_relative: float = 1e-4

    @property
    def dt(self) -> float:
        return self.T / self.steps


@dataclass
class PathBatch:
    paths: np.ndarray        # (n, N+1) stock prices
    hit: np.ndarray          # (n, N+1) barrier hit on or before date i
    delta_an: np.ndarray     # (n, N)   analytical Delta at t_0..t_{N-1}
    liability: np.ndarray    # (n, N+1) V_0..V_{N-1} model value, V_N = payoff
    premium: float


def build_batch(paths: np.ndarray, m: MarketParams) -> PathBatch:
    n, num_dates = paths.shape
    N = num_dates - 1
    hit = np.minimum.accumulate(paths, axis=1) <= m.H
    tau = m.T - np.arange(N) * m.dt                      # (N,)
    tau_grid = np.broadcast_to(tau, (n, N))
    S = paths[:, :-1]
    delta_an = analytical_delta_vec(S, m.K, m.H, tau_grid, m.r, m.sigma_model,
                                    hit[:, :-1], m.bump_relative)
    liability = np.empty((n, num_dates))
    liability[:, :-1] = price_dip_vec(S, m.K, m.H, tau_grid, m.r, m.sigma_model, hit[:, :-1])
    liability[:, -1] = np.where(hit[:, -1], np.maximum(m.K - paths[:, -1], 0.0), 0.0)
    premium = float(price_dip_vec(np.array([m.S0]), m.K, m.H, np.array([m.T]), m.r,
                                  m.sigma_model, np.array([False]))[0])
    return PathBatch(paths, hit, delta_an, liability, premium)


def simulate_batch(m: MarketParams, num_paths: int, seed: int) -> PathBatch:
    paths = simulate_gbm(m.S0, m.T, m.sigma_true, m.mu, num_steps=m.steps,
                         num_paths=num_paths, random_seed=seed)
    return build_batch(paths, m)


# ----------------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------------

class BatchedHedgingEnv:
    """Runs n hedging episodes in parallel. All episodes have length N."""

    def __init__(self, m: MarketParams, transaction_cost: float, risk_aversion: float,
                 beta: float = 0.5, delta_min: float = -3.0, delta_max: float = 0.5):
        self.m = m
        self.k = transaction_cost
        self.kappa = risk_aversion
        self.beta = beta
        self.delta_min = delta_min
        self.delta_max = delta_max
        self.growth = np.exp(m.r * m.dt)
        self.vol_scale = m.sigma_model * np.sqrt(m.T)

    def reset(self, batch: PathBatch) -> np.ndarray:
        self.b = batch
        n = batch.paths.shape[0]
        self.i = 0
        self.N = batch.paths.shape[1] - 1
        self.cash = np.full(n, batch.premium)   # D_{i-1} before rebalancing (D_{-1} = premium)
        self.prev_delta = np.zeros(n)           # Delta_{-1} = 0
        self.positions = np.empty((n, self.N))
        self.raw_pnl = np.zeros(n)              # running sum of unshaped rewards
        self.total_cost = np.zeros(n)
        self.turnover = np.zeros(n)
        return self._obs()

    def _obs(self) -> np.ndarray:
        i, b, m = self.i, self.b, self.m
        S = b.paths[:, i]
        n = len(S)
        obs = np.empty((n, OBS_DIM), dtype=np.float32)
        obs[:, 0] = (self.N - i) / self.N
        obs[:, 1] = np.log(S / m.K) / self.vol_scale
        obs[:, 2] = np.log(S / m.H) / self.vol_scale
        obs[:, 3] = b.hit[:, i]
        obs[:, 4] = self.prev_delta
        obs[:, 5] = b.delta_an[:, i]
        return obs

    def action_to_delta(self, action: np.ndarray, i: int | None = None) -> np.ndarray:
        i = self.i if i is None else i
        a = np.clip(action, -1.0, 1.0)
        return np.clip(self.b.delta_an[:, i] + self.beta * a, self.delta_min, self.delta_max)

    def step(self, action: np.ndarray):
        """Returns (next_obs or None, shaped_reward, raw_reward, done)."""
        i, b = self.i, self.b
        S, S_next = b.paths[:, i], b.paths[:, i + 1]
        delta = self.action_to_delta(action)
        trade = delta - self.prev_delta
        cost = self.k * np.abs(trade) * S

        # Rebalance at t_i: cash accrues from t_{i-1} (not at t_0), then trade.
        cash = (self.cash * self.growth if i > 0 else self.cash) - trade * S - cost

        reward = (delta * (S_next - S) + (self.growth - 1.0) * cash
                  - (b.liability[:, i + 1] - b.liability[:, i]) - cost)
        self.turnover += np.abs(trade)
        self.total_cost += cost

        done = i == self.N - 1
        if done:  # liquidate at T
            liq_cost = self.k * np.abs(delta) * S_next
            reward = reward - liq_cost
            self.turnover += np.abs(delta)
            self.total_cost += liq_cost

        self.positions[:, i] = delta
        self.prev_delta = delta
        self.cash = cash
        self.raw_pnl += reward
        self.i += 1
        shaped = reward - 0.5 * self.kappa * reward**2
        return (None if done else self._obs()), shaped, reward, done
