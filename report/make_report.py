"""Collect the figures and tables used in the written report into report/.

Run from the project root after the pricing, hedging and PPO scripts:
    python report/make_report.py
"""

import json
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_FIG, SRC_TAB = ROOT / "results" / "figures", ROOT / "results" / "tables"
OUT_FIG, OUT_TAB = ROOT / "report" / "figures", ROOT / "report" / "tables"

FIGURES = [
    "nn_predicted_vs_true_sample.png",
    "hedging_analytical_pnl_hist.png",
    "ppo_path_example.png",
    "ppo_comparison_pnl_hist.png",
    "ppo_comparison_cost_sensitivity.png",
]


def to_markdown(frame: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(frame.columns) + " |", "| " + " | ".join("---" for _ in frame.columns) + " |"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    OUT_TAB.mkdir(parents=True, exist_ok=True)
    for name in FIGURES:
        shutil.copy2(SRC_FIG / name, OUT_FIG / name)

    # 1. Pricing: four-method comparison on the baseline contract.
    for ext in ("md", "csv"):
        shutil.copy2(SRC_TAB / f"pricing_comparison.{ext}", OUT_TAB / f"pricing_comparison.{ext}")

    # 2. Pricing: neural-network accuracy by split.
    nn = json.loads((SRC_TAB / "nn_metrics.json").read_text())
    nn_rows = pd.DataFrame([{
        "Split": split.capitalize(), "Contracts": f"{nn[split]['n']:,}",
        "MAE": f"{nn[split]['mae']:.4f}", "RMSE": f"{nn[split]['rmse']:.4f}",
        "Max abs error": f"{nn[split]['max_abs_error']:.3f}",
        "Mean relative error (price > 0.1)": f"{nn[split]['mean_relative_error(price>0.1)']:.2%}",
    } for split in ("train", "validation", "test")])
    (OUT_TAB / "nn_accuracy.md").write_text(
        to_markdown(nn_rows)
        + f"\nInference time: {nn['inference_microseconds_per_contract']:.2f} µs per contract (batched); "
        f"training {nn['training_seconds']:.0f} s, best epoch {nn['best_epoch']}.\n")

    # 3. Hedging: chosen metrics on terminal P&L (10,000 test paths).
    h = pd.read_csv(SRC_TAB / "ppo_comparison.csv")
    h = h[h["strategy"] != "Analytical Δ clipped"].reset_index(drop=True)
    label = [s + (f" (κ={k:g})" if s == "PPO" else "") for s, k in zip(h["strategy"], h["kappa"])]
    cost = [f"{c:.1%}" for c in h["transaction_cost"]]
    summary = pd.DataFrame({
        "Strategy": label, "Transaction cost": cost,
        "Mean P&L": h["mean_pnl"].map("{:+.3f}".format),
        "Std P&L": h["std_pnl"].map("{:.3f}".format),
        "CVaR 5%": h["cvar_5"].map("{:+.3f}".format),
        "Turnover (shares)": h["mean_turnover"].map("{:.3f}".format),
        "Total cost": h["mean_transaction_cost"].map("{:.3f}".format),
    })
    quantiles = pd.DataFrame({
        "Strategy": label, "Transaction cost": cost,
        **{f"q{q}%": h[f"q{q:02d}"].map("{:+.3f}".format) for q in (1, 5, 50, 95, 99)},
    })
    (OUT_TAB / "hedging_summary.md").write_text(to_markdown(summary))
    (OUT_TAB / "hedging_quantiles.md").write_text(to_markdown(quantiles))
    h[["strategy", "transaction_cost", "kappa", "mean_pnl", "std_pnl", "cvar_5", "q01", "q05", "q50",
       "q95", "q99", "mean_turnover", "mean_transaction_cost"]].to_csv(
        OUT_TAB / "hedging_metrics.csv", index=False, float_format="%.6f")

    print(f"Report material written to {ROOT / 'report'}")


if __name__ == "__main__":
    main()
