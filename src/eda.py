"""Analyse exploratoire : déséquilibre, saisonnalité, segments, dérive temporelle."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config, data

MONTH_LABELS = {
    1: "jan", 2: "feb", 3: "mar", 4: "apr", 5: "may", 6: "jun",
    7: "jul", 8: "aug", 9: "sep", 10: "oct", 11: "nov", 12: "dec",
}


def _save(fig, name: str):
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  figure -> {path.relative_to(config.ROOT)}")


def run() -> dict:
    print("== EDA ==")
    raw = data.load_raw()
    X, y = data.clean(raw)
    summary = data.summarize(raw, y)
    print(f"  {summary['n_rows']} lignes, {summary['n_positive']} positifs "
          f"({summary['positive_rate']:.2%})")

    # 1. Déséquilibre + taux de succès par mois
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    counts = y.value_counts().sort_index()
    axes[0].bar(["non", "oui"], counts.to_numpy(), color=["#8c8c8c", "#2b7bba"])
    for i, v in enumerate(counts.to_numpy()):
        axes[0].text(i, v + 400, f"{v}\n{v / len(y):.1%}", ha="center", fontsize=9)
    axes[0].set(title="Distribution de la cible", ylabel="Clients")

    by_month = raw.assign(y=y).groupby("month", observed=True)["y"].agg(["mean", "size"])
    by_month["num"] = by_month.index.map(data.MONTHS)
    by_month = by_month.sort_values("num")
    axes[1].bar([MONTH_LABELS[m] for m in by_month["num"]], by_month["mean"] * 100,
                color="#2b7bba")
    axes[1].set(title="Taux de souscription par mois de contact", ylabel="% de oui")
    _save(fig, "eda_target_and_month.png")

    # 2. Taux de succès par profession et par résultat de campagne précédente
    df = raw.assign(y=y)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    by_job = (df.groupby("job", observed=True)["y"].agg(["mean", "size"])
                .query("size >= 200").sort_values("mean"))
    axes[0].barh(by_job.index, by_job["mean"] * 100, color="#4c9f70")
    axes[0].axvline(y.mean() * 100, color="k", ls="--", lw=1, label="moyenne globale")
    axes[0].set(title="Taux de souscription par profession", xlabel="% de oui")
    axes[0].legend(fontsize=8)

    by_pout = df.groupby("poutcome", observed=True)["y"].agg(["mean", "size"])
    axes[1].bar(by_pout.index, by_pout["mean"] * 100, color="#c0562f")
    for i, (m, n) in enumerate(zip(by_pout["mean"], by_pout["size"])):
        axes[1].text(i, m * 100 + 1, f"n={n}", ha="center", fontsize=8)
    axes[1].set(title="Taux de souscription selon la campagne précédente", ylabel="% de oui")
    _save(fig, "eda_segments.png")

    # 3. Corrélations des variables numériques (dont la cible)
    num_cols = ["age", "campaign", "previous", "pdays", "emp.var.rate",
                "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed",
                "duration", "y"]
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center",
                    fontsize=6, color="white" if abs(corr.iat[i, j]) > 0.5 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Corrélations (noter duration ↔ y : la fuite)")
    _save(fig, "eda_correlations.png")

    # 4. Dérive temporelle : euribor3m et taux de succès par bloc chronologique
    n_blocks = 20
    df = df.reset_index(drop=True)
    df["block"] = pd.qcut(df.index, n_blocks, labels=False)
    drift = df.groupby("block").agg(
        euribor3m=("euribor3m", "mean"),
        taux=("y", "mean"),
        rate=("emp.var.rate", "mean"),
    )
    fig, ax1 = plt.subplots(figsize=(9, 4.5))
    ax1.plot(drift.index, drift["euribor3m"], color="tab:red", marker="o", ms=3,
             label="euribor3m (moyenne)")
    ax1.set(xlabel="Bloc chronologique (1 = mai 2008 … 20 = nov. 2010)",
            ylabel="euribor3m")
    ax2 = ax1.twinx()
    ax2.plot(drift["taux"] * 100, color="tab:blue", marker="s", ms=3,
             label="taux de souscription (%)")
    ax2.set_ylabel("% de oui")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
    ax1.set_title("Dérive temporelle : macro-économie et taux de succès")
    _save(fig, "eda_drift.png")

    summary["success_by_month"] = {
        k: round(float(v), 4) for k, v in by_month["mean"].items()
    }
    summary["success_by_poutcome"] = {
        k: round(float(v), 4) for k, v in by_pout["mean"].items()
    }
    summary["corr_duration_y"] = round(float(df["duration"].corr(df["y"])), 3)
    return summary
