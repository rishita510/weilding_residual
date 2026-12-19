"""Figures for the report."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"A_pure_ML": "tab:red", "B_rosenthal": "tab:gray", "C_residual": "tab:blue"}
LABELS = {"A_pure_ML": "A: pure ML", "B_rosenthal": "B: Rosenthal only", "C_residual": "C: Rosenthal + ML residual"}


def learning_curves(df, out_path, metric="rmse", ylabel="curve RMSE [K]"):
    """Error vs number of training simulations, one panel per test set."""
    sets = list(df["test_set"].unique())
    fig, axes = plt.subplots(1, len(sets), figsize=(5.5 * len(sets), 4), squeeze=False)
    for ax, ts in zip(axes[0], sets):
        sub = df[df["test_set"] == ts]
        base = sub[sub["model"] == "B_rosenthal"][metric].mean()
        ax.axhline(base, color=COLORS["B_rosenthal"], ls="--", label=LABELS["B_rosenthal"])
        for m in ["A_pure_ML", "C_residual"]:
            g = sub[sub["model"] == m].groupby("n_train_runs")[metric].agg(["mean", "std"]).reset_index()
            ax.errorbar(g["n_train_runs"], g["mean"], yerr=g["std"].fillna(0), marker="o",
                        capsize=3, color=COLORS[m], label=LABELS[m])
        ax.set(xscale="log", xlabel="number of training simulations", ylabel=ylabel,
               title=f"Test set: {ts}")
        ax.grid(alpha=0.3)
        ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def overlays(tau, cases, out_path):
    """cases: list of dicts with keys title, true, rosenthal, pure_ml, residual."""
    fig, axes = plt.subplots(1, len(cases), figsize=(5 * len(cases), 3.8), squeeze=False)
    for ax, c in zip(axes[0], cases):
        ax.plot(tau, c["true"], "k", lw=2, label="FD ground truth")
        ax.plot(tau, c["rosenthal"], "--", color=COLORS["B_rosenthal"], label="B: Rosenthal")
        ax.plot(tau, c["pure_ml"], color=COLORS["A_pure_ML"], label="A: pure ML")
        ax.plot(tau, c["residual"], color=COLORS["C_residual"], label="C: residual")
        ax.set(xlabel="time relative to source passing [s]", ylabel="T [C]", title=c["title"])
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)