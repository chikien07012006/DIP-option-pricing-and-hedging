"""Train PPO hedgers: one policy per (transaction cost, kappa), one seed.

For every run, fresh real-world GBM paths are drawn each iteration. The
deterministic policy is evaluated on fixed validation paths every few
iterations; the checkpoint with the lowest validation RMSE of terminal P&L
(distance from the target P&L = 0) is kept. Afterwards, kappa is selected per
transaction cost on the same validation metric.

Run from the project root:
    python -m hedging.train_ppo                          # all costs x all kappas
    python -m hedging.train_ppo --costs 0.005 --kappas 1 # a subset
    python -m hedging.train_ppo --iterations 10          # quick smoke run
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from hedging.ppo_agent import PPO, PPOConfig
from hedging.ppo_env import OBS_DIM, BatchedHedgingEnv, MarketParams, simulate_batch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "configs"
TABLE_DIR = PROJECT_ROOT / "results" / "tables"
CHECKPOINT_DIR = PROJECT_ROOT / "results" / "checkpoints" / "ppo"


def load_setup() -> tuple[MarketParams, dict, dict]:
    with open(CONFIG_DIR / "pricing.yaml") as handle:
        pricing = yaml.safe_load(handle)
    with open(CONFIG_DIR / "hedging.yaml") as handle:
        hedging = yaml.safe_load(handle)
    with open(CONFIG_DIR / "ppo.yaml") as handle:
        ppo = yaml.safe_load(handle)
    c, mk = pricing["contract"], pricing["market"]
    m = MarketParams(
        S0=c["spot_price"], K=c["strike_price"], H=c["barrier_level"], T=c["maturity"],
        steps=c["monitoring_steps"], r=mk["risk_free_rate"], mu=mk["expected_return"],
        sigma_true=hedging["simulation"]["true_volatility"],
        sigma_model=hedging["hedger"]["model_volatility"],
        bump_relative=hedging["hedger"]["delta_bump_relative"],
    )
    return m, hedging, ppo


def run_name(cost: float, kappa: float) -> str:
    return f"ppo_tc{cost:g}_kappa{kappa:g}"


def make_env(m: MarketParams, ppo_cfg: dict, cost: float, kappa: float) -> BatchedHedgingEnv:
    e = ppo_cfg["env"]
    return BatchedHedgingEnv(m, cost, kappa, beta=e["beta"],
                             delta_min=e["delta_min"], delta_max=e["delta_max"])


def pnl_metrics(pnl: np.ndarray) -> dict:
    return {"mean": float(pnl.mean()), "std": float(pnl.std(ddof=1)),
            "rmse": float(np.sqrt(np.mean(pnl**2)))}


def train_one(m, ppo_cfg, cost, kappa, val_batch, iterations, position) -> dict:
    name = run_name(cost, kappa)
    tr = ppo_cfg["training"]
    agent = PPO(OBS_DIM, PPOConfig(**ppo_cfg["ppo"]), seed=ppo_cfg["seed"])
    env = make_env(m, ppo_cfg, cost, kappa)
    val_env = make_env(m, ppo_cfg, cost, kappa)
    val_every = ppo_cfg["validation"]["every"]

    # Validation of the untrained policy (mu ~ 0, i.e. ~ analytical Delta).
    best = pnl_metrics(agent.run_deterministic(val_env, val_batch).raw_pnl)
    best_iter = 0
    agent.save(CHECKPOINT_DIR / f"{name}.pt", {"cost": cost, "kappa": kappa, "iteration": 0})
    history = []

    bar = tqdm(range(1, iterations + 1), desc=name, position=position, leave=True, ncols=110)
    for it in bar:
        batch = simulate_batch(m, tr["paths_per_iteration"],
                               seed=tr["train_seed_offset"] + ppo_cfg["seed"] * 10_000 + it)
        buf, info = agent.collect(env, batch)
        stats = agent.update(buf, progress=(it - 1) / iterations)
        row = {"iteration": it, "timesteps": it * buf.rewards.size, **info, **stats}

        if it % val_every == 0 or it == iterations:
            val = pnl_metrics(agent.run_deterministic(val_env, val_batch).raw_pnl)
            row.update({f"val_{k}": v for k, v in val.items()},
                       val_turnover=float(val_env.turnover.mean()))
            if val["rmse"] < best["rmse"]:
                best, best_iter = val, it
                agent.save(CHECKPOINT_DIR / f"{name}.pt",
                           {"cost": cost, "kappa": kappa, "iteration": it})
        history.append(row)
        bar.set_postfix(val_rmse=f"{row.get('val_rmse', float('nan')):.3f}",
                        best=f"{best['rmse']:.3f}", std_a=f"{stats['action_std']:.3f}",
                        kl=f"{stats['approx_kl']:.4f}")

    pd.DataFrame(history).to_csv(TABLE_DIR / f"{name}_history.csv", index=False, float_format="%.6f")
    return {"run": name, "transaction_cost": cost, "kappa": kappa, "best_iteration": best_iter,
            **{f"val_{k}": v for k, v in best.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--costs", type=float, nargs="+", help="transaction costs (default: hedging.yaml)")
    parser.add_argument("--kappas", type=float, nargs="+", help="risk aversions (default: ppo.yaml)")
    parser.add_argument("--iterations", type=int, help="override training.iterations")
    args = parser.parse_args()

    m, hedging, ppo_cfg = load_setup()
    costs = args.costs or hedging["transaction_costs"]
    kappas = args.kappas or ppo_cfg["risk_aversion"]
    iterations = args.iterations or ppo_cfg["training"]["iterations"]

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    v = ppo_cfg["validation"]
    val_batch = simulate_batch(m, v["num_paths"], seed=v["random_seed"])
    steps = iterations * ppo_cfg["training"]["paths_per_iteration"] * m.steps
    print(f"{len(costs)} costs x {len(kappas)} kappas = {len(costs) * len(kappas)} runs, "
          f"{iterations} iterations ({steps:,} steps) each | validation paths {v['num_paths']:,}")

    start = time.perf_counter()
    rows = []
    runs = [(c, k) for c in costs for k in kappas]
    for cost, kappa in tqdm(runs, desc="all runs", position=0, ncols=110):
        rows.append(train_one(m, ppo_cfg, cost, kappa, val_batch, iterations, position=1))

    results = pd.DataFrame(rows)
    # Merge with earlier runs so subsets can be trained separately.
    sel_path = TABLE_DIR / "ppo_validation_runs.csv"
    if sel_path.exists():
        old = pd.read_csv(sel_path)
        old = old[~old["run"].isin(results["run"])]
        results = pd.concat([old, results], ignore_index=True)
    results = results.sort_values(["transaction_cost", "kappa"]).reset_index(drop=True)
    results["selected"] = False
    best_idx = results.groupby("transaction_cost")["val_rmse"].idxmin()
    results.loc[best_idx, "selected"] = True
    results.to_csv(sel_path, index=False, float_format="%.6f")

    selection = {f"{c:g}": float(results.loc[i, "kappa"]) for c, i in best_idx.items()}
    with open(TABLE_DIR / "ppo_selected_kappa.json", "w") as handle:
        json.dump(selection, handle, indent=2)

    print(f"\nTraining time: {(time.perf_counter() - start) / 60:.1f} min")
    print(results.to_string(index=False))
    print(f"\nSelected kappa per cost (validation RMSE): {selection}")


if __name__ == "__main__":
    main()
