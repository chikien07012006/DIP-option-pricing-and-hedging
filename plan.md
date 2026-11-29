# Implementation Plan

## Objective

Build a reproducible workflow for pricing and dynamically hedging a down-and-in European put. The workflow will compare analytical, simulation-based, and learning-based methods under a common set of assumptions and evaluation metrics.

## Phase 1 — Simulation and pricing foundation ✅ closed

- [x] Implement exact discrete-time GBM path simulation.
- [x] Create a GBM visualisation with the initial price and down barrier.
- [x] Implement the down-and-in put payoff with discrete daily barrier monitoring (inside both Monte Carlo pricers).
- [x] Implement vanilla Black--Scholes put pricing and the closed-form Reiner--Rubinstein down-and-in put price.
- [x] Implement standard Monte Carlo pricing, including standard error and 95% confidence intervals.
- [x] Implement Monte Carlo with antithetic variates and report the variance-reduction ratio.
- [x] Compare Monte Carlo results with the closed-form analytical benchmark (`pricing/compare_methods.py`).
- [ ] *(deferred)* Validate in--out parity on matched simulation paths: `DIP + DOP = vanilla put`.
- [ ] *(deferred)* Convergence / variance-reduction figures across path budgets.
- [ ] *(deferred)* Unit tests for the pricing modules.

**Delivered:** pricing modules, pricing-comparison table (`results/tables/pricing_comparison.*`), confidence intervals, and variance-reduction ratio.

**Decisions:**
- All methods are benchmarked against the continuous-monitoring Reiner--Rubinstein price with no continuity correction. The Monte Carlo bias therefore includes the continuous-vs-daily monitoring gap (≈ −0.28 on the baseline contract).
- Variance reduction is compared at an equal path budget: 100,000 standard paths vs 50,000 antithetic pairs.

## Phase 2 — Neural-network pricing surrogate ✅ closed

- [x] Generate valid synthetic contracts subject to `S0 > H` and `H < K`, using Latin-hypercube sampling (140,000 contracts).
- [x] Generate labels with the analytical pricing engine and split data into train, validation, and test sets (100k / 20k / 20k).
- [x] Train an MLP with architecture `6 → 128 → 128 → 64 → 1` (ReLU after each hidden layer, linear output), Adam optimization, MSE loss, and early stopping.
- [x] Report MAE, RMSE, relative error, and inference time.
- [x] Analyse errors by moneyness, volatility, maturity, and proximity to the barrier.
- [x] Plot predicted vs analytical prices and the NN-implied volatility surface.
- [ ] *(deferred)* Compare raw and normalized features.

**Delivered:** dataset-generation and split scripts, trained checkpoint (`results/checkpoints/dip_mlp.pt`), learning curves, metrics (`results/tables/nn_metrics.json`), error breakdown, and figures.

**Decisions:**
- Inputs: `spot_price, strike_price, barrier_to_spot_ratio, time_to_maturity, volatility, risk_free_rate`. `barrier_level` is dropped because it equals `spot_price × barrier_to_spot_ratio`.
- Inputs are standardised with train-set mean and standard deviation; the target is the raw analytical price, with no target scaling.

## Phase 3 — Classical dynamic hedging ✅ closed (extensions deferred)

- [x] Vectorise Monte Carlo pricing for bump-and-revalue Delta. Inner paths are simulated as growth factors `S_T = S·R_T`, `min S = S·min R` and shared across all hedge paths.
- [x] Implement self-financing portfolio accounting for stock holdings, cash, transaction costs, and terminal liquidation (`hedging/portfolio.py`).
- [x] Mark the liability as a barrier option before activation and a vanilla put after activation.
- [x] Strategy 1: analytical Delta hedging with central finite differences of the closed form and daily rebalancing (`hedging/analytical_delta.py`).
- [x] Strategy 2: Monte Carlo Delta hedging with Common Random Numbers (`hedging/mc_delta.py`).
- [x] Run paired strategy comparisons on the same real-world price paths (`hedging/run_mc_hedge.py`).
- [x] Evaluate transaction-cost sensitivity at 0%, 0.1%, 0.5%, and 1%.
- [ ] *(deferred)* Compare daily and weekly rebalancing (`rebalance_every: 5` in `configs/hedging.yaml`).
- [ ] *(deferred)* Evaluate volatility misspecification with true volatilities of 20% and 40% versus a 30% hedging model (`true_volatility`).
- [ ] *(deferred)* Repeat the MC-Delta run over several inner-path seeds before drawing conclusions on std/CVaR differences.

**Delivered:** terminal P&L distributions, cost-sensitivity summaries, turnover, CVaR, a pathwise hedge illustration on a barrier-hit path, and the two-strategy comparison table (`results/tables/hedging_comparison.*`).

**Decisions:**
- The hedger is short one DIP and holds Δ shares, where Δ < 0 means a short stock position. The target is terminal P&L = 0 on every path.
- Accounting: `Cash_0 = premium − Δ_0·S_0`, `Cash_t = Cash_{t−1}·e^{rΔt} − (Δ_t − Δ_{t−1})·S_t`, `P&L_T = Cash_T + Δ_T·S_T − payoff`. A proportional cost applies to every trade, including the initial position and the terminal liquidation.
- 10,000 real-world GBM paths (μ = 3%, σ = 30%). Both strategies use the same premium: the Reiner--Rubinstein price, 4.2622.
- Analytical Δ: central difference of the closed form, h = 1e-4·S, before knock-in; Black--Scholes put Δ after knock-in.
- MC Δ: forward difference `[V(S+h) − V(S)]/h` with h = 1%·S. M = 5,000 fresh inner paths per date, with daily barrier monitoring. V(S) and V(S+h) use the same paths (CRN).
- Metrics: mean P&L, std P&L, 5% CVaR, quantiles, turnover, and total cost. MAE/RMSE are dropped from the report because, with target 0, RMSE² = mean² + std². RMSE is still used internally to select PPO checkpoints and κ.
- The only realistic imperfection studied is transaction costs (0, 0.1%, 0.5%, 1%).

## Phase 4 — PPO dynamic hedging ✅ closed

- [x] Build a vectorised hedging environment (`hedging/ppo_env.py`, not Gymnasium) with state `(τ/T, ln(S/K), ln(S/H), barrier-hit flag, previous Delta, analytical Delta)`. Log-moneyness features are scaled by `σ√T`.
- [x] Define continuous actions as bounded residuals on the analytical Delta: `Δ = clip(Δ_an + 0.5·a, −3, 0.5)`.
- [x] Reward: daily self-financing P&L change `R` (net of costs) with a mean--variance penalty, `R − κ/2·R²`. `Σ R` equals the terminal P&L.
- [x] Implement PPO from scratch in PyTorch (`hedging/ppo_agent.py`): Monte Carlo returns, no GAE, clip objective, critic MSE, entropy term, KL early stop, data discarded every iteration.
- [x] Train one policy per (cost, κ), with κ ∈ {1, 10} and costs {0, 0.1%, 0.5%, 1%}: 8 runs, one seed (`hedging/train_ppo.py`).
- [x] Select the checkpoint and κ on validation paths (seed 2027). Evaluate the deterministic policy on the test paths (seed 2026) shared with strategies 1–2 (`hedging/run_ppo_hedge.py`).
- [x] Compare PPO with analytical-Delta and Monte-Carlo-Delta hedging.
- [x] Consistency tests (`tests/test_ppo_env.py`). With a = 0, the env reproduces the clipped analytical hedge path by path, and the sum of rewards equals the portfolio P&L.
- [ ] *(deferred)* Several training seeds.
- [ ] *(deferred)* Terminal-variance reward `−(P_{i+1}² − P_i²)`, which sums to `−P&L_T²` and needs cumulative P&L in the state.

**Delivered:** checkpoints (`results/checkpoints/ppo/`), learning curves, validation and selected-κ tables, test comparison (`results/tables/ppo_comparison.*`, `ppo_kappa_test.csv`), and the figures `ppo_comparison_pnl_hist`, `ppo_comparison_cost_sensitivity`, `ppo_path_example` and `ppo_policy_map`.

**Results:**
- Selected κ: 1 at 0%, 0.5% and 1% cost; 10 at 0.1%. At 0% and 0.1%, the two κ values are practically equal.
- Without costs, PPO matches MC Δ on std (1.47 vs 1.45) and has the best CVaR (−2.63).
- At 1% cost, PPO has turnover 3.55 vs 4.65, std 2.26 vs 2.89, and CVaR −9.85 vs −13.03 compared with analytical Δ.
- A larger κ does worse at high cost. The per-step `R²` penalty makes the policy track the liability daily and underweights costs, which have the same sign every day.

**Decisions:**
- A residual action, so that the untrained policy is the analytical hedge (last actor layer initialised with gain 0.01).
- Position limit [−3, 0.5]. The analytical Δ falls below −3 on 3.5% of test paths (minimum −7.4). Part of PPO's gain over analytical Δ comes from this limit.
- The premium is the Reiner--Rubinstein price, the same as for strategies 1–2.

## Final validation and reporting

- [x] Use identical initial premiums, price paths, monitoring schedules, and accounting rules in all hedge comparisons.
- [x] Report pricing accuracy, statistical efficiency, and runtime for every pricing method.
- [x] Report mean P&L, standard deviation, 5% CVaR, quantiles, turnover, and total cost for every hedging strategy.
- [x] Collect the report figures and tables in `report/` (`report/make_report.py`).
- [ ] Keep negative results: PPO is an experimental extension and does not need to outperform classical Delta hedging for the project to be complete.
