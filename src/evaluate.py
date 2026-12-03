"""Métriques orientées ciblage : PR-AUC, lift, profit et graphiques."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from . import config

THRESHOLDS = np.round(np.arange(0.02, 1.00, 0.01), 2)


def predict_proba(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def _metrics_from_pred(y_true, pred, y_score) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_score)), 4),
        "brier": round(float(brier_score_loss(y_true, np.clip(y_score, 0, 1))), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "predicted_positive_rate": round(float(pred.mean()), 4),
        "true_positive": int(tp),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_negative": int(tn),
    }


def metrics_at_rate(y_true, y_score, rate: float = 0.20) -> dict:
    """Métriques quand on appelle les `rate` mieux scorés (règle par rang).

    Robuste à la dérive temporelle et aux probabilités non calibrées : seule
    l'ordre des scores compte, ce qui correspond au budget d'appels réel.
    """
    y = np.asarray(y_true)
    n_call = max(int(len(y) * rate), 1)
    order = np.argsort(-np.asarray(y_score), kind="mergesort")[:n_call]
    pred = np.zeros(len(y), dtype=int)
    pred[order] = 1
    out = _metrics_from_pred(y, pred, y_score)
    out["call_budget"] = round(float(n_call / len(y)), 3)
    return out


def score_metrics(y_true, y_score, threshold: float) -> dict:
    pred = (np.asarray(y_score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 3),
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_score)), 4),
        "brier": round(float(brier_score_loss(y_true, np.clip(y_score, 0, 1))), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "predicted_positive_rate": round(float(pred.mean()), 4),
        "true_positive": int(tp),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_negative": int(tn),
    }


def profit(y_true, y_score, threshold: float) -> float:
    """Profit simulé : marge par conversion moins coût des appels passés."""
    y = np.asarray(y_true)
    pred = np.asarray(y_score) >= threshold
    tp = int(((pred) & (y == 1)).sum())
    fp = int(((pred) & (y == 0)).sum())
    return tp * config.VALUE_PER_CONVERSION - (tp + fp) * config.COST_PER_CALL


def tune_threshold(y_true, y_score, values=THRESHOLDS) -> tuple[float, pd.DataFrame]:
    """Seuil maximisant le profit simulé sur la validation."""
    rows = [
        {
            "threshold": float(t),
            "profit": profit(y_true, y_score, t),
            "precision": float(precision_score(y_true, np.asarray(y_score) >= t, zero_division=0)),
            "recall": float(recall_score(y_true, np.asarray(y_score) >= t, zero_division=0)),
        }
        for t in values
    ]
    table = pd.DataFrame(rows)
    best = float(table.loc[table["profit"].idxmax(), "threshold"])
    return best, table


def lift_table(y_true, y_score, n_bins: int = 10) -> pd.DataFrame:
    """Gains cumulés par décile de score (du plus probable au moins probable)."""
    df = pd.DataFrame({"y": np.asarray(y_true), "score": np.asarray(y_score)})
    df = df.sort_values("score", ascending=False, kind="mergesort").reset_index(drop=True)
    df["bin"] = pd.qcut(df.index, n_bins, labels=False) + 1
    total_pos = max(int(df["y"].sum()), 1)
    base_rate = float(df["y"].mean())

    rows = []
    for b, g in df.groupby("bin", sort=True):
        rows.append(
            {
                "decile": int(b),
                "n": int(len(g)),
                "positives": int(g["y"].sum()),
                "response_rate": round(float(g["y"].mean()), 4),
                "lift": round(float(g["y"].mean() / base_rate), 2) if base_rate else float("nan"),
                "captured": int(g["y"].sum()),
            }
        )
    out = pd.DataFrame(rows)
    out["cum_captured"] = out["captured"].cumsum()
    out["cum_share_of_positives"] = (out["cum_captured"] / total_pos).round(4)
    out["cum_share_of_contacts"] = (out["n"].cumsum() / len(df)).round(4)
    return out


def lift_at(y_true, y_score, k: float = 0.10) -> float:
    """Nombre de fois plus de succès dans le top k% vs un tirage au hasard."""
    n = max(int(len(y_score) * k), 1)
    order = np.argsort(-np.asarray(y_score), kind="mergesort")[:n]
    y = np.asarray(y_true)
    base = y.mean()
    if base == 0:
        return float("nan")
    return round(float(y[order].mean() / base), 2)


def response_rate_at(y_true, y_score, k: float = 0.10) -> float:
    n = max(int(len(y_score) * k), 1)
    order = np.argsort(-np.asarray(y_score), kind="mergesort")[:n]
    return round(float(np.asarray(y_true)[order].mean()), 4)


def plot_evaluation(y_true, scores: dict[str, np.ndarray], figures_dir, prefix: str = "test"):
    """Courbes ROC, précision-rappel et gains cumulés pour chaque modèle."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    for name, s in scores.items():
        fpr, tpr, _ = roc_curve(y_true, s)
        axes[0].plot(fpr, tpr, lw=1.6,
                     label=f"{name} (AUC={roc_auc_score(y_true, s):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set(xlabel="Taux de faux positifs", ylabel="Taux de vrais positifs",
                title="Courbe ROC")
    axes[0].legend(fontsize=8, loc="lower right")

    for name, s in scores.items():
        prec, rec, _ = precision_recall_curve(y_true, s)
        axes[1].plot(rec, prec, lw=1.6,
                     label=f"{name} (AP={average_precision_score(y_true, s):.3f})")
    base = float(np.mean(y_true))
    axes[1].axhline(base, color="k", ls="--", lw=1, label=f"hasard ({base:.2f})")
    axes[1].set(xlabel="Rappel", ylabel="Précision", title="Courbe précision-rappel")
    axes[1].legend(fontsize=8)

    for name, s in scores.items():
        table = lift_table(y_true, s)
        x = np.r_[0, table["cum_share_of_contacts"].to_numpy()]
        yv = np.r_[0, table["cum_share_of_positives"].to_numpy()]
        axes[2].plot(x * 100, yv * 100, marker="o", ms=3, lw=1.6, label=name)
    axes[2].plot([0, 100], [0, 100], "k--", lw=1, label="hasard")
    axes[2].set(xlabel="% des clients appelés (classés par score)",
                ylabel="% des souscriptions captées", title="Gains cumulés (lift)")
    axes[2].legend(fontsize=8)

    fig.suptitle("Évaluation — Bank Marketing", fontsize=12)
    fig.tight_layout()
    path = figures_dir / f"{prefix}_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_threshold_curves(y_true, y_score, table: pd.DataFrame, best: float, figures_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(table["threshold"], table["profit"], color="tab:blue", lw=2, label="Profit (€)")
    ax1.axvline(best, color="tab:blue", ls=":", lw=1.2)
    ax1.set(xlabel="Seuil de décision", ylabel="Profit simulé (€)")
    ax2 = ax1.twinx()
    ax2.plot(table["threshold"], table["precision"], color="tab:orange", lw=1.4, label="Précision")
    ax2.plot(table["threshold"], table["recall"], color="tab:green", lw=1.4, label="Rappel")
    ax2.set_ylabel("Précision / Rappel")
    lines = ax1.get_lines()[:1] + ax2.get_lines()[:2]
    ax1.legend(lines, [l.get_label() for l in lines], fontsize=8, loc="center right")
    ax1.set_title(f"Choix du seuil (optimum profit = {best:.2f})")
    fig.tight_layout()
    path = figures_dir / "threshold_profit.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
