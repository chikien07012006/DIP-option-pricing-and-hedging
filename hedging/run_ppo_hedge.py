"""Strategy 3 (PPO) evaluation and comparison with Strategies 1 and 2.

All strategies hedge the same 10,000 real-world test paths (hedging.yaml seed),
start from the same premium and use hedging/portfolio.py for the P&L. For each
transaction cost the PPO policy with the kappa selected on validation
(results/tables/ppo_selected_kappa.json) is run deterministically (a = mu(s)).

"Analytical Δ clipped" is the analytical Delta clipped to the PPO position
limits [-3, 0.5]. It is exactly what the PPO policy does with a = 0, so it
separates the effect of the position limits from what PPO learned.

Run from the project root (after python -m hedging.train_ppo):
    python -m hedging.run_ppo_hedge
"""

from __future__ import annotations

import argparse
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from hedging.analytical_delta import option_value_path
from hedging.mc_delta import mc_delta_positions
from hedging.portfolio import run_self_financing_hedge
from hedging.ppo_agent import PPO
from hedging.ppo_env import OBS_DIM, analytical_delta_vec, simulate_batch
from hedging.run_analytical_hedge import FIGURE_DIR, to_markdown
from hedging.train_ppo import CHECKPOINT_DIR, TABLE_DIR, load_setup, make_env, run_name


COLORS = {"Unhedged": "tab:gray", "Analytical Δ": "tab:blue", "Analytical Δ clipped": "tab:cyan",
          "MC Δ (CRN)": "tab:orange", "PPO": "tab:green"}


def full_metrics(result: dict, positions: np.ndarray, unhedged_var: float, cvar_level: float) -> dict:
    pnl = result["pnl"]
    worst = np.sort(pnl)[: max(1, int(np.ceil(cvar_level * len(pnl))))]
    q = np.quantile(pnl, [0.01, 0.05, 0.5, 0.95, 0.99])
    return {
        "mean_pnl": pnl.mean(), "std_pnl": pnl.std(ddof=1),
        "mae_pnl": np.abs(pnl).mean(), "rmse_pnl": np.sqrt(np.mean(pnl**2)),
        "q01": q[0], "q05": q[1], "q50": q[2], "q95": q[3], "q99": q[4],
        f"cvar_{int(round(cvar_level * 100))}": worst.mean(),
        "hedge_effectiveness": 1.0 - pnl.var(ddof=1) / unhedged_var,
        "mean_turnover": result["turnover"].mean(),
        "mean_transaction_cost": result["transaction_costs"].mean(),
        "max_abs_position": np.abs(positions).max(),
    }


def ppo_positions(m, ppo_cfg, batch, cost, kappa):
    agent, ckpt = PPO.load(CHECKPOINT_DIR / f"{run_name(cost, kappa)}.pt", OBS_DIM)
    env = agent.run_deterministic(make_env(m, ppo_cfg, cost, kappa), batch)
    return env.positions.copy(), agent, ckpt


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_learning_curves(costs, kappas, baseline_val_rmse, output):
    fig, axes = plt.subplots(2, len(costs), figsize=(4.2 * len(costs), 7), squeeze=False)
    for j, cost in enumerate(costs):
        for kappa in kappas:
            path = TABLE_DIR / f"{run_name(cost, kappa)}_history.csv"
            if not path.exists():
                continue
            h = pd.read_csv(path).dropna(subset=["val_rmse"])
            axes[0, j].plot(h["iteration"], h["val_rmse"], marker=".", label=f"PPO κ={kappa:g}")
            axes[1, j].plot(h["iteration"], h["val_turnover"], marker=".", label=f"PPO κ={kappa:g}")
        axes[0, j].axhline(baseline_val_rmse[cost]["rmse"], color="tab:cyan", linestyle="--",
                           label="Analytical Δ clipped")
        axes[1, j].axhline(baseline_val_rmse[cost]["turnover"], color="tab:cyan", linestyle="--")
        axes[0, j].set_title(f"Transaction cost {cost:.1%}")
        axes[1, j].set_xlabel("PPO iteration")
        for ax in axes[:, j]:
            ax.grid(True, alpha=0.25)
    axes[0, 0].set_ylabel("Validation RMSE of P&L")
    axes[1, 0].set_ylabel("Validation turnover (shares)")
    axes[0, 0].legend()
    fig.suptitle("PPO training:\ndeterministic policy on validation paths", fontsize=11)
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def plot_pnl_hist(pnl, costs, output):
    fig, axes = plt.subplots(1, len(costs), figsize=(4.5 * len(costs), 4.2), squeeze=False)
    for ax, cost in zip(axes[0], costs):
        names = ["Analytical Δ", "MC Δ (CRN)", "PPO"]
        data = [pnl[(n, cost)] for n in names]
        lo, hi = np.percentile(np.concatenate(data), [0.3, 99.7])
        bins = np.linspace(lo, hi, 90)
        for n, d in zip(names, data):
            ax.hist(d, bins=bins, histtype="step", linewidth=1.4, color=COLORS[n],
                    label=f"{n} (std {d.std(ddof=1):.2f})")
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1)
        ax.set_title(f"Transaction cost {cost:.1%}")
        ax.set_xlabel("Terminal P&L")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.25)
    axes[0, 0].set_ylabel("Number of paths")
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def plot_cost_sensitivity(summary, cvar_key, output):
    metrics = [("mean_pnl", "Mean P&L"), ("std_pnl", "Std P&L"), ("rmse_pnl", "RMSE of P&L"),
               (cvar_key, "CVaR 5%"), ("mean_turnover", "Turnover (shares)")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 4))
    for name in ["Analytical Δ", "Analytical Δ clipped", "MC Δ (CRN)", "PPO"]:
        part = summary[summary["strategy"] == name]
        for ax, (col, _) in zip(axes, metrics):
            ax.plot(part["transaction_cost"] * 100, part[col], marker="o", color=COLORS[name], label=name)
    for ax, (_, title) in zip(axes, metrics):
        ax.set_title(title)
        ax.set_xlabel("Transaction cost (%)")
        ax.grid(True, alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def plot_path(j, paths, positions, results, cost, m, output):
    path = paths[j]
    days = np.arange(len(path))
    hit_day = int(np.argmax(path <= m.H))
    liability = option_value_path(path, m.K, m.H, m.T, m.r, m.sigma_model)

    fig, axes = plt.subplots(4, 1, figsize=(11, 13), sharex=True)
    axes[0].plot(days, path, color="black", label="Stock price")
    axes[0].axhline(m.H, color="red", linestyle="--", label=f"Barrier H = {m.H:g}")
    axes[0].axhline(m.K, color="grey", linestyle=":", label=f"Strike K = {m.K:g}")
    axes[0].set_ylabel("Price")
    axes[0].set_title(f"Three hedgers on the same barrier-hit path (knock-in day {hit_day}, "
                      f"transaction cost {cost:.1%})")
    axes[0].legend(loc="upper right")

    for name, pos in positions.items():
        axes[1].step(days[:-1], pos[j], where="post", color=COLORS[name], label=name)
        pv = results[name]["portfolio_value"][j]
        axes[2].plot(days, pv, color=COLORS[name], label=f"{name} (final P&L {results[name]['pnl'][j]:+.2f})")
        trades = np.abs(np.diff(np.concatenate([[0.0], pos[j], [0.0]])))
        cum_cost = np.cumsum(cost * trades * path)
        axes[3].plot(days, cum_cost, color=COLORS[name], label=name)
    axes[2].plot(days, liability, color="black", linestyle="--", linewidth=1,
                 label="Liability (RR value / payoff)")
    axes[1].set_ylabel("Shares held (Δ)")
    axes[1].legend(loc="lower left")
    axes[2].set_ylabel("Hedge portfolio (cash + Δ·S)")
    axes[2].legend(loc="upper left", fontsize=8)
    axes[3].set_ylabel("Cumulative transaction cost")
    axes[3].set_xlabel("Trading day")
    axes[3].legend(loc="upper left")
    for ax in axes:
        ax.axvline(hit_day, color="red", alpha=0.3)
        ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def plot_policy_map(agents, m, ppo_cfg, output):
    """Learned correction beta * mu(s) before knock-in, with Delta_{i-1} = Delta_analytical."""
    import torch

    spots = np.linspace(m.H + 0.5, 125, 120)
    days_left = np.arange(m.steps, 0, -1)
    S, D = np.meshgrid(spots, days_left)
    tau = D * m.dt
    delta = analytical_delta_vec(S.ravel(), m.K, m.H, tau.ravel(), m.r, m.sigma_model,
                                 np.zeros(S.size, bool), m.bump_relative)
    scale = m.sigma_model * np.sqrt(m.T)
    obs = np.column_stack([D.ravel() / m.steps, np.log(S.ravel() / m.K) / scale,
                           np.log(S.ravel() / m.H) / scale, np.zeros(S.size), delta, delta]).astype(np.float32)
    beta = ppo_cfg["env"]["beta"]

    fig, axes = plt.subplots(1, len(agents), figsize=(4.6 * len(agents), 4.2), squeeze=False)
    for ax, (label, agent) in zip(axes[0], agents.items()):
        with torch.no_grad():
            mu = agent.net.mean(torch.as_tensor(obs)).numpy()
        corr = (beta * np.clip(mu, -1, 1)).reshape(S.shape)
        lim = max(np.abs(corr).max(), 1e-3)
        im = ax.pcolormesh(spots, days_left, corr, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="auto")
        ax.set_title(label, fontsize=9)
        ax.set_xlabel("Spot S")
        fig.colorbar(im, ax=ax, label="Δ_PPO − Δ_analytical")
    axes[0, 0].set_ylabel("Days to maturity")
    fig.suptitle("Learned correction to the analytical Delta\n(before knock-in, previous position = analytical Δ)", fontsize=11)
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--path-cost", type=float, default=0.005,
                        help="transaction cost used in the pathwise illustration")
    args = parser.parse_args()

    m, hedging, ppo_cfg = load_setup()
    sim, mc_cfg = hedging["simulation"], hedging["mc_delta"]
    cvar_level = hedging["evaluation"]["cvar_level"]
    cvar_key = f"cvar_{int(round(cvar_level * 100))}"

    with open(TABLE_DIR / "ppo_selected_kappa.json") as handle:
        selected = {float(c): k for c, k in json.load(handle).items()}
    costs = [c for c in hedging["transaction_costs"] if c in selected]
    missing = [c for c in hedging["transaction_costs"] if c not in selected]
    if missing:
        print(f"WARNING: no trained PPO policy for costs {missing}; they are skipped.")

    # ---- test paths: identical to Strategies 1 and 2 --------------------
    batch = simulate_batch(m, sim["num_paths"], seed=sim["random_seed"])
    paths = batch.paths
    print(f"Test paths: {len(paths):,} (seed {sim['random_seed']}) | premium {batch.premium:.4f} "
          f"| barrier hit {batch.hit[:, -1].mean():.1%}")

    e = ppo_cfg["env"]
    pos = {"Analytical Δ": batch.delta_an,
           "Analytical Δ clipped": np.clip(batch.delta_an, e["delta_min"], e["delta_max"])}
    start = time.perf_counter()
    print("Computing MC Δ (CRN) positions ...")
    pos["MC Δ (CRN)"] = mc_delta_positions(
        paths, m.K, m.H, m.T, m.r, m.sigma_model, num_inner=mc_cfg["inner_paths"],
        bump_relative=mc_cfg["bump_relative"], random_seed=mc_cfg["random_seed"])
    print(f"  done in {time.perf_counter() - start:.1f}s")

    common = dict(premium=batch.premium, risk_free_rate=m.r, dt=m.dt, strike=m.K, barrier=m.H)
    unhedged = run_self_financing_hedge(paths, np.zeros_like(batch.delta_an), transaction_cost=0.0, **common)
    unhedged_var = unhedged["pnl"].var(ddof=1)

    rows = [{"strategy": "Unhedged", "transaction_cost": 0.0, "kappa": np.nan,
             **full_metrics(unhedged, np.zeros(1), unhedged_var, cvar_level)}]
    kappa_rows, pnl, results_by_cost, ppo_pos_by_cost, agents = [], {}, {}, {}, {}

    jobs = [(c, k) for c in costs for k in ppo_cfg["risk_aversion"]
            if (CHECKPOINT_DIR / f"{run_name(c, k)}.pt").exists()]
    for cost, kappa in tqdm(jobs, desc="PPO test runs", ncols=100):
        p, agent, ckpt = ppo_positions(m, ppo_cfg, batch, cost, kappa)
        res = run_self_financing_hedge(paths, p, transaction_cost=cost, **common)
        kappa_rows.append({"transaction_cost": cost, "kappa": kappa, "selected": kappa == selected[cost],
                           "best_iteration": ckpt.get("iteration"),
                           **full_metrics(res, p, unhedged_var, cvar_level)})
        if kappa == selected[cost]:
            ppo_pos_by_cost[cost] = p
            agents[f"cost {cost:.1%}, κ={kappa:g}"] = agent

    for cost in tqdm(costs, desc="Classical strategies", ncols=100):
        results_by_cost[cost] = {}
        for name, p in list(pos.items()) + [("PPO", ppo_pos_by_cost[cost])]:
            res = run_self_financing_hedge(paths, p, transaction_cost=cost, **common)
            results_by_cost[cost][name] = res
            pnl[(name, cost)] = res["pnl"]
            rows.append({"strategy": name, "transaction_cost": cost,
                         "kappa": selected[cost] if name == "PPO" else np.nan,
                         **full_metrics(res, p, unhedged_var, cvar_level)})

    summary = pd.DataFrame(rows)
    kappa_table = pd.DataFrame(kappa_rows)

    # ---- tables ----------------------------------------------------------
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(TABLE_DIR / "ppo_comparison.csv", index=False, float_format="%.6f")
    kappa_table.to_csv(TABLE_DIR / "ppo_kappa_test.csv", index=False, float_format="%.6f")

    display = pd.DataFrame({
        "Strategy": [s + (f" (κ={k:g})" if s == "PPO" else "") for s, k in zip(summary["strategy"], summary["kappa"])],
        "Transaction cost": [f"{c:.1%}" for c in summary["transaction_cost"]],
        "Mean P&L": summary["mean_pnl"].map("{:+.4f}".format),
        "Std P&L": summary["std_pnl"].map("{:.4f}".format),
        "RMSE": summary["rmse_pnl"].map("{:.4f}".format),
        f"CVaR {cvar_level:.0%}": summary[cvar_key].map("{:+.4f}".format),
        "HE": summary["hedge_effectiveness"].map("{:.1%}".format),
        "Turnover": summary["mean_turnover"].map("{:.3f}".format),
        "Total cost": summary["mean_transaction_cost"].map("{:.4f}".format),
        "Max |Δ|": summary["max_abs_position"].map("{:.2f}".format),
    })
    markdown = to_markdown(display)
    (TABLE_DIR / "ppo_comparison.md").write_text(markdown + "\n")

    # Paired differences PPO - analytical (same paths).
    paired = {}
    for cost in costs:
        d = pnl[("PPO", cost)] - pnl[("Analytical Δ", cost)]
        paired[f"{cost:g}"] = {"mean_pnl_diff": float(d.mean()),
                               "se_mean_pnl_diff": float(d.std(ddof=1) / np.sqrt(len(d))),
                               "rmse_ppo": float(np.sqrt(np.mean(pnl[("PPO", cost)] ** 2))),
                               "rmse_analytical": float(np.sqrt(np.mean(pnl[("Analytical Δ", cost)] ** 2)))}
    with open(TABLE_DIR / "ppo_comparison_metadata.json", "w") as handle:
        json.dump({"num_test_paths": len(paths), "premium": batch.premium,
                   "selected_kappa": {f"{c:g}": selected[c] for c in costs},
                   "paired_ppo_minus_analytical": paired}, handle, indent=2)

    # ---- figures ---------------------------------------------------------
    print("Drawing figures ...")
    v = ppo_cfg["validation"]
    val_batch = simulate_batch(m, v["num_paths"], seed=v["random_seed"])
    val_pos = np.clip(val_batch.delta_an, e["delta_min"], e["delta_max"])
    baseline_val = {}
    for cost in costs:
        r = run_self_financing_hedge(val_batch.paths, val_pos, val_batch.premium, m.r, m.dt, cost, m.K, m.H)
        baseline_val[cost] = {"rmse": float(np.sqrt(np.mean(r["pnl"] ** 2))), "turnover": float(r["turnover"].mean())}
    plot_learning_curves(costs, ppo_cfg["risk_aversion"], baseline_val, FIGURE_DIR / "ppo_learning_curves.png")
    plot_pnl_hist(pnl, costs, FIGURE_DIR / "ppo_comparison_pnl_hist.png")
    plot_cost_sensitivity(summary, cvar_key, FIGURE_DIR / "ppo_comparison_cost_sensitivity.png")

    path_cost = args.path_cost if args.path_cost in costs else costs[-1]
    j = int(np.flatnonzero(unhedged["barrier_hit"])[0])  # same path as the earlier illustrations
    show = {n: (ppo_pos_by_cost[path_cost] if n == "PPO" else pos[n])
            for n in ["Analytical Δ", "MC Δ (CRN)", "PPO"]}
    plot_path(j, paths, show, results_by_cost[path_cost], path_cost, m, FIGURE_DIR / "ppo_path_example.png")
    plot_policy_map(agents, m, ppo_cfg, FIGURE_DIR / "ppo_policy_map.png")

    print("\n" + markdown)
    print("\nPPO on test paths, both kappas:")
    print(kappa_table[["transaction_cost", "kappa", "selected", "best_iteration", "mean_pnl", "std_pnl",
                       "rmse_pnl", cvar_key, "mean_turnover"]].to_string(index=False))
    print(f"\nSaved tables to {TABLE_DIR} and figures to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
