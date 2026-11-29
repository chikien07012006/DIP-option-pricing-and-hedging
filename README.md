# Down-and-In Put Pricing and Dynamic Hedging

A research-oriented Python project for pricing and dynamically hedging a down-and-in European put (DIP). The repository combines a closed-form barrier-option benchmark, Monte Carlo simulation, neural-network pricing, and reinforcement-learning hedging in one reproducible workflow.

## What this repository does

- Simulates underlying-price paths with Geometric Brownian Motion (GBM).
- Prices a down-and-in put with a closed-form Black--Scholes / Reiner--Rubinstein benchmark.
- Estimates prices with standard Monte Carlo and antithetic variates.
- Trains an MLP pricing surrogate on synthetically generated contracts.
- Compares analytical-Delta, Monte-Carlo-Delta, and PPO-based dynamic hedging.
- Evaluates hedging error, tail risk, turnover, and transaction costs under different market scenarios.

## Down-and-in put

The option has strike `K`, lower barrier `H < K`, and maturity `T`. It becomes active only when the underlying price reaches or falls below `H` at least once before maturity. Its payoff is

`max(K - S_T, 0) × 1{min(S_t) ≤ H}`

The simulation model assumes that the underlying follows GBM:

`dS_t = μ S_t dt + σ S_t dW_t`

Pricing uses risk-neutral drift `r`; hedging experiments can instead use the real-world drift `μ`.

## GBM simulation

The currently implemented simulator generates exact discrete GBM paths and saves the visualisation below. The dashed red line is the down barrier; a path crossing it activates the option.

![Simulated GBM paths and down barrier](results/figures/gbm_simulation.png)

Run the simulation and regenerate the figure with:

```bash
python -m stock_simulation.visualize
```

## Methodology

### Pricing

| Method | Purpose |
| --- | --- |
| Closed-form Black--Scholes / Reiner--Rubinstein | Analytical pricing benchmark for the barrier option. |
| Standard Monte Carlo | Estimates the discounted expected payoff from simulated paths. |
| Antithetic variates | Reduces Monte Carlo estimator variance by pairing shocks `Z` and `-Z`. |
| MLP regressor | Approximates prices from six standardised contract and market features. |

The Monte Carlo pricers monitor the barrier daily (63 dates). The closed form assumes continuous monitoring and is used without a continuity correction.

The MLP (`6 → 128 → 128 → 64 → 1`, ReLU, linear output) is trained with Adam, MSE loss, and early stopping. Its training data are 140,000 Latin-hypercube contracts labelled with the closed form and split 100k / 20k / 20k. Its inputs are spot, strike, barrier-to-spot ratio, maturity, volatility, and rate, standardised with train-set statistics. The target is the raw price.

### Dynamic hedging

The hedger sells one DIP, receives the premium, and holds Δ shares of the stock. Δ < 0, so the hedge is a short stock position. All hedgers share the same simulated real-world paths, the same premium, and the same self-financing accounting:

```text
Cash_0 = premium − Δ_0·S_0 − cost_0
Cash_t = Cash_{t−1}·e^{rΔt} − (Δ_t − Δ_{t−1})·S_t − cost_t
P&L_T  = Cash_T + Δ_T·S_T − cost_T − payoff
```

`cost = transaction cost × |shares traded| × S`. The target is P&L = 0 on every path.

1. **Analytical Delta:** a central finite difference of the closed-form DIP price before knock-in, then the Black--Scholes put Delta `N(d1) − 1` after knock-in.
2. **Monte Carlo Delta (CRN):** a forward difference `[V(S+h) − V(S)]/h` with h = 1%·S. V is a Monte Carlo price with daily barrier monitoring over the remaining dates. Each date draws 5,000 fresh inner paths, and V(S) and V(S+h) reuse them (common random numbers). Because GBM is multiplicative, the inner paths are simulated once per date as growth factors and shared by all hedge paths.
3. **PPO hedger:** a reinforcement-learning policy that corrects the analytical Delta, taking its previous position and transaction costs into account. PPO is written from scratch in PyTorch (`hedging/ppo_agent.py`) and trained on a vectorised environment (`hedging/ppo_env.py`) that uses the same accounting as `hedging/portfolio.py`.

| Component | Design |
| --- | --- |
| State | `τ/T`, `ln(S/K)/(σ√T)`, `ln(S/H)/(σ√T)`, barrier-hit flag `I`, previous position `Δ_{i−1}`, analytical Delta `Δ_an` |
| Action | residual `a ∈ [−1, 1]`; position `Δ = clip(Δ_an + 0.5·a, −3, 0.5)` |
| Reward | `R − κ/2·R²`, where `R` is the daily change in `cash + Δ·S − liability` minus costs. Summed over the episode, `R` telescopes to the terminal P&L. |
| Algorithm | Gaussian actor and separate critic (MLP 64-64, tanh). Monte Carlo returns `Q_t = Σ_{k≥t} R_k` (γ = 1, no GAE), advantage `A = Q − V_old`, clip ε = 0.2, value MSE, KL early stop at 0.02, data discarded after each iteration. |
| Training | 150 iterations × 1,024 fresh GBM paths. One seed. One policy per (cost, κ) with κ ∈ {1, 10}. |
| Selection | The checkpoint and κ are chosen on 5,000 validation paths (seed 2027) by RMSE of terminal P&L. Test paths (seed 2026) are never used in training or selection. |

The initial actor outputs a ≈ 0, so training starts from the analytical-Delta hedge.

## Baseline experiment

The default pricing configuration is in [`configs/pricing.yaml`](configs/pricing.yaml).

| Parameter | Value |
| --- | ---: |
| Initial spot / strike / barrier | 100 / 100 / 85 |
| Maturity | 0.25 years (3 months) |
| Monitoring dates | 63 daily observations |
| Volatility / risk-free rate | 30% / 3% |
| Real-world drift | 3% |
| Transaction-cost scenarios | 0, 0.1%, 0.5%, 1% |

## Pricing results

### Method comparison on the baseline contract

Both Monte Carlo estimators use 100,000 paths: 50,000 antithetic pairs in the antithetic case. Bias is measured against the continuous-monitoring Reiner--Rubinstein (RR) price.

| Method | Price | Bias vs reference | SE / CI 95% | Estimator variance | VRR | Runtime per pricing |
| --- | --- | --- | --- | --- | --- | --- |
| Reiner-Rubinstein (closed form) | 4.2622 | — (benchmark) | — | 0 | — | 2.8 µs |
| Standard Monte Carlo | 3.9854 | -0.2768 (vs RR) | 0.0249 / [3.9366, 4.0342] | 6.198e-04 | 1.00 | 3.07 s |
| Monte Carlo antithetic variates | 3.9852 | -0.2770 (vs RR) | 0.0214 / [3.9432, 4.0272] | 4.600e-04 | 1.35 | 2.33 s |
| Neural network (MLP) | 4.2991 | +0.0370 (vs RR) | — | — | — | 24.5 µs (0.17 µs/contract batched) |

- **Monitoring gap.** Both Monte Carlo prices sit about 0.28 (6.5%) below the closed form. This difference is not simulation error. Daily monitoring misses intraday barrier crossings, so fewer paths knock in than under continuous monitoring.
- **Antithetic variates.** At equal path budget, antithetic sampling cuts estimator variance by a factor of 1.35. The implied pair correlation is −0.26, and the standard error falls by about 16%. Including runtime, efficiency improves about 1.8×. The gain is modest because most paths never hit the barrier and pay zero.
- **Neural network.** The MLP is within 0.04 (0.9%) of the closed form. For a single contract it is slower than the closed form because of framework overhead. In batch it prices about 0.17 µs per contract, roughly 10⁵× faster than Monte Carlo.

VRR is the variance-reduction ratio: standard-MC estimator variance divided by antithetic estimator variance at the same number of paths.

### Neural-network accuracy

These errors are measured against closed-form labels on the raw price scale.

| Split | MAE | RMSE | Max abs error | Mean relative error (price > 0.1) |
| --- | ---: | ---: | ---: | ---: |
| Train | 0.0308 | 0.0416 | 0.592 | 1.16% |
| Validation | 0.0323 | 0.0442 | 0.535 | 1.22% |
| Test | 0.0322 | 0.0445 | 0.692 | 1.18% |

About 3% of test predictions are slightly negative. All of them are contracts whose true price is close to zero, and the linear output layer is unbounded.

![MLP predicted vs analytical prices on 20 test contracts](results/figures/nn_predicted_vs_true_sample.png)

The implied-volatility surface below takes the MLP price at each (spot, maturity) point, with K = 100, H = 85, r = 3% and σ = 30%. It then inverts the closed form to recover σ. The labels come from a constant-volatility model, so a perfect network would give a flat surface at 0.30. The mean absolute deviation is 0.001. The spikes at high spot and short maturity occur where the price is nearly zero and almost insensitive to σ.

![NN-implied volatility surface](results/figures/nn_implied_volatility_surface.png)

### Reproducing the pricing results

```bash
python -m data.generate_pricing_dataset   # 140k labelled contracts -> data/pricing_dataset.csv
python -m data.split_pricing_dataset      # train / validation / test CSVs
python -m pricing.neural_network          # train + evaluate the MLP
python -m pricing.nn_visualize            # predicted-vs-true and implied-vol figures
python -m pricing.compare_methods         # four-method comparison table
```

Outputs are written to `results/tables/`, `results/figures/`, and `results/checkpoints/`.

## Hedging results

The setup has 10,000 real-world GBM paths (μ = 3%, σ = 30%), daily rebalancing over 63 dates, and a premium of 4.2622 (Reiner--Rubinstein). The barrier is hit on 25.2% of paths. Both strategies hedge the same paths. Turnover is the number of shares traded per path.

| Strategy | Transaction cost | Mean P&L | Std P&L | CVaR 5% | Turnover (shares) |
| --- | --- | --- | --- | --- | --- |
| Unhedged | 0.0% | +0.2106 | 8.0213 | -22.6111 | 0.000 |
| Analytical Δ | 0.0% | +0.2402 | 1.6124 | -2.8912 | 4.652 |
| Analytical Δ | 0.1% | -0.2045 | 1.5775 | -3.7159 | 4.652 |
| Analytical Δ | 0.5% | -1.9830 | 1.8896 | -7.5523 | 4.652 |
| Analytical Δ | 1.0% | -4.2061 | 2.8910 | -13.0314 | 4.652 |
| MC Δ (CRN) | 0.0% | +0.2534 | 1.4507 | -3.4765 | 4.585 |
| MC Δ (CRN) | 0.1% | -0.1858 | 1.5047 | -4.3395 | 4.585 |
| MC Δ (CRN) | 0.5% | -1.9424 | 2.0093 | -8.0281 | 4.585 |
| MC Δ (CRN) | 1.0% | -4.1383 | 2.9677 | -12.9543 | 4.585 |

- **Hedging works.** Both strategies remove about 96–97% of the unhedged P&L variance, and 5% CVaR improves from −22.6 to about −3.
- **The mean P&L is positive (+0.24 to +0.25) without costs.** The premium is the continuous-monitoring price, but the contract is monitored daily. The seller keeps this monitoring gap, so the mean is not a hedging gain.
- **Analytical vs MC Δ.** MC Δ is consistent with daily monitoring, so its Delta is less extreme near the barrier and std P&L is lower (1.45 vs 1.61). Its Monte Carlo noise (about ±0.025 per date) fattens the left tail, so CVaR is worse (−3.48 vs −2.89). With costs of 0.5% or more, MC std is higher. The two strategies have similar turnover, and MC Δ is about 5× slower (17.5 s vs 3.3 s for 10,000 paths). These differences come from a single inner-path seed.
- **Transaction costs.** Each 0.1% of cost lowers mean P&L by about 0.44, which matches cost × turnover × S.

![Terminal P&L distributions of the two hedging strategies](results/figures/hedging_comparison_pnl_hist.png)

On a barrier-hit path, Delta falls well below −1 as the price approaches the barrier near maturity. The analytical Delta reaches −3.0 and the MC Delta −2.4. After knock-in, Delta jumps back to the vanilla-put Delta, about −1, so both hedgers buy back stock in one large trade. On this path, terminal P&L is +2.47 (analytical) and −0.84 (MC), against −11.61 unhedged.

![Both hedging strategies on the same barrier-hit path](results/figures/hedging_comparison_path_example.png)

### PPO vs classical hedging

All strategies are evaluated on the same 10,000 test paths. The PPO κ shown for each cost is the one selected on validation.

| Strategy | Transaction cost | Mean P&L | Std P&L | CVaR 5% | Turnover (shares) | Total cost |
| --- | --- | --- | --- | --- | --- | --- |
| Unhedged | 0.0% | +0.211 | 8.021 | -22.611 | 0.000 | 0.000 |
| Analytical Δ | 0.0% | +0.240 | 1.612 | -2.891 | 4.652 | 0.000 |
| MC Δ (CRN) | 0.0% | +0.253 | 1.451 | -3.477 | 4.585 | 0.000 |
| PPO (κ=1) | 0.0% | +0.253 | 1.472 | -2.631 | 4.486 | 0.000 |
| Analytical Δ | 0.1% | -0.204 | 1.578 | -3.716 | 4.652 | 0.443 |
| MC Δ (CRN) | 0.1% | -0.186 | 1.505 | -4.340 | 4.585 | 0.437 |
| PPO (κ=10) | 0.1% | -0.176 | 1.451 | -3.411 | 4.480 | 0.428 |
| Analytical Δ | 0.5% | -1.983 | 1.890 | -7.552 | 4.652 | 2.215 |
| MC Δ (CRN) | 0.5% | -1.942 | 2.009 | -8.028 | 4.585 | 2.187 |
| PPO (κ=1) | 0.5% | -1.596 | 1.681 | -6.351 | 3.881 | 1.847 |
| Analytical Δ | 1.0% | -4.206 | 2.891 | -13.031 | 4.652 | 4.430 |
| MC Δ (CRN) | 1.0% | -4.138 | 2.968 | -12.954 | 4.585 | 4.374 |
| PPO (κ=1) | 1.0% | -3.129 | 2.257 | -9.847 | 3.554 | 3.378 |

- **Without costs**, PPO is about as good as MC Δ on std (1.47 vs 1.45) and has the best CVaR (−2.63). The gain over analytical Δ comes mostly from two things: the position limit [−3, 0.5] and a smaller short position near the barrier, which is consistent with daily rather than continuous monitoring (see `results/figures/ppo_policy_map.png`).
- **With costs of 0.5% and 1%**, PPO trades less (turnover 3.55 vs 4.65 at 1%), so it pays about 1 less in costs. It also has the best mean, std and CVaR: at 1%, CVaR is −9.85 vs −13.03 for analytical Δ.
- **κ.** At 0% and 0.1% cost, κ = 1 and κ = 10 give almost the same test results. At 0.5% and 1%, κ = 1 is better. The penalty `κ/2·R²` acts on each daily R, not on terminal P&L. Costs have the same sign every day, so a large κ pushes the policy to track the liability daily and trade more. See `results/tables/ppo_kappa_test.csv`.
- **Limitations.** There is one training seed. PPO is a correction to the analytical Delta, not a hedge learned from scratch. Volatility misspecification is not tested.

![Terminal P&L distributions: analytical Δ, MC Δ and PPO](results/figures/ppo_comparison_pnl_hist.png)

![Hedging metrics across transaction costs](results/figures/ppo_comparison_cost_sensitivity.png)

![PPO and the classical hedges on one barrier-hit path (0.5% cost)](results/figures/ppo_path_example.png)

### Reproducing the hedging results

```bash
python -m hedging.run_analytical_hedge   # strategy 1 only
python -m hedging.run_mc_hedge           # strategy 2 + comparison with strategy 1
python -m hedging.train_ppo              # strategy 3: 4 costs x 2 kappas = 8 runs (~20 min on CPU)
python -m hedging.run_ppo_hedge          # test evaluation of all strategies + PPO figures (~25 s)
python -m pytest tests/                  # PPO environment consistency checks
```

`train_ppo` accepts `--costs`, `--kappas` and `--iterations` to train a subset or run a quick smoke test.

Settings are in [`configs/hedging.yaml`](configs/hedging.yaml) and [`configs/ppo.yaml`](configs/ppo.yaml).

## Report bundle

`python report/make_report.py` copies the figures and tables used in the written report into `report/figures/` and `report/tables/`.

## Evaluation

Pricing methods are assessed with MAE, RMSE, relative error, confidence intervals, estimator variance, and runtime. Hedging strategies are compared against the target P&L = 0. All metrics use terminal P&L across test paths: mean, std, 5% CVaR (mean P&L of the worst 5% of paths), quantiles (1%, 5%, 50%, 95%, 99%), turnover, and total transaction cost.

## Project layout

```text
configs/             # Pricing, hedging, and PPO experiment settings
pricing/             # Analytical, Monte Carlo, and neural-network pricing modules,
                     # NN figures (nn_visualize.py) and method comparison (compare_methods.py)
hedging/             # Self-financing accounting, analytical and MC Delta, PPO env/agent,
                     # training and evaluation scripts
tests/               # PPO environment consistency tests
stock_simulation/    # GBM path generator and plotting utility
data/                # Dataset generation / split scripts and generated CSVs
results/figures/     # Generated charts (GBM, NN, hedging, PPO)
results/tables/      # Pricing, NN, hedging and PPO tables
results/checkpoints/ # Trained MLP and PPO checkpoints (results/checkpoints/ppo/)
report/              # Figures and tables selected for the written report
plan.md              # Implementation roadmap
```

## Installation

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate       # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

See [plan.md](plan.md) for the implementation roadmap and validation criteria.
