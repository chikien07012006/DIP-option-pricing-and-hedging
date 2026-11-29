"""Consistency checks: the PPO environment with action a = 0 must reproduce
Strategy 1 (analytical Delta) path by path, with the same accounting."""

import numpy as np
import pytest

from hedging.analytical_delta import analytical_delta_positions, option_value_path
from hedging.portfolio import run_self_financing_hedge
from hedging.ppo_env import BatchedHedgingEnv, MarketParams, simulate_batch
from pricing.analytical import price_dip

M = MarketParams(S0=100.0, K=100.0, H=85.0, T=0.25, steps=63, r=0.03, mu=0.03,
                 sigma_true=0.30, sigma_model=0.30)


@pytest.fixture(scope="module")
def batch():
    return simulate_batch(M, 400, seed=11)


def test_premium_and_delta_match_closed_form(batch):
    assert batch.premium == pytest.approx(price_dip(M.S0, M.K, M.H, M.T, M.r, M.sigma_model), abs=1e-12)
    ref = analytical_delta_positions(batch.paths, M.K, M.H, M.T, M.r, M.sigma_model)
    np.testing.assert_allclose(batch.delta_an, ref, atol=1e-7)


def test_liability_matches_model_value(batch):
    for j in range(5):
        ref = option_value_path(batch.paths[j], M.K, M.H, M.T, M.r, M.sigma_model)
        np.testing.assert_allclose(batch.liability[j], ref, atol=1e-10)


@pytest.mark.parametrize("cost", [0.0, 0.005])
def test_zero_action_reproduces_analytical_hedge(batch, cost):
    env = BatchedHedgingEnv(M, cost, risk_aversion=0.0)
    env.reset(batch)
    n = batch.paths.shape[0]
    for _ in range(M.steps):
        env.step(np.zeros(n))
    # a = 0 gives the analytical Delta clipped to the position limits [-3, 0.5].
    clipped = np.clip(batch.delta_an, env.delta_min, env.delta_max)
    ref = run_self_financing_hedge(batch.paths, clipped, batch.premium, M.r, M.dt,
                                   cost, M.K, M.H)
    np.testing.assert_allclose(env.positions, clipped)
    np.testing.assert_allclose(env.raw_pnl, ref["pnl"], atol=1e-9)
    np.testing.assert_allclose(env.turnover, ref["turnover"], atol=1e-12)
    np.testing.assert_allclose(env.total_cost, ref["transaction_costs"], atol=1e-9)


def test_random_actions_sum_of_rewards_is_pnl(batch):
    rng = np.random.default_rng(0)
    env = BatchedHedgingEnv(M, 0.01, risk_aversion=1.0)
    env.reset(batch)
    n = batch.paths.shape[0]
    for _ in range(M.steps):
        env.step(rng.normal(0, 1, n))
    ref = run_self_financing_hedge(batch.paths, env.positions, batch.premium, M.r, M.dt,
                                   0.01, M.K, M.H)
    np.testing.assert_allclose(env.raw_pnl, ref["pnl"], atol=1e-9)
