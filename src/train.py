"""Entraînement, sélection de modèle, seuil métier, évaluation finale et rapport."""

from __future__ import annotations

import json
import time
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    RandomizedSearchCV,
    TimeSeriesSplit,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:  # sklearn >= 1.6
    from sklearn.frozen import FrozenEstimator
except ImportError:  # pragma: no cover
    FrozenEstimator = None

from . import config, data, eda, evaluate

warnings.filterwarnings(
    "ignore", message="`sklearn.utils.parallel.delayed`.*", category=UserWarning
)


def build_preprocessor(scale: bool, extra_numeric: tuple[str, ...] = ()) -> ColumnTransformer:
    numeric = StandardScaler() if scale else "passthrough"
    return ColumnTransformer(
        [
            ("num", numeric, config.NUMERIC + list(extra_numeric)),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), config.CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    )


def candidate_models() -> dict:
    return {
        "Baseline (majoritaire)": Pipeline([
            ("prep", build_preprocessor(scale=False)),
            ("clf", DummyClassifier(strategy="prior")),
        ]),
        "Régression logistique": Pipeline([
            ("prep", build_preprocessor(scale=True)),
            ("clf", LogisticRegression(max_iter=3000, class_weight="balanced")),
        ]),
        "Random Forest": Pipeline([
            ("prep", build_preprocessor(scale=False)),
            ("clf", RandomForestClassifier(
                n_estimators=400, min_samples_leaf=5, max_features="sqrt",
                class_weight="balanced_subsample", n_jobs=-1,
                random_state=config.RANDOM_STATE,
            )),
        ]),
        "HistGradientBoosting": Pipeline([
            ("prep", build_preprocessor(scale=False)),
            ("clf", HistGradientBoostingClassifier(
                learning_rate=0.06, max_iter=300, max_leaf_nodes=31,
                l2_regularization=1.0, class_weight="balanced",
                random_state=config.RANDOM_STATE,
            )),
        ]),
    }


SEARCH_SPACES = {
            "Random Forest": {
        "clf__min_samples_leaf": [2, 5, 10, 20],
        "clf__max_features": ["sqrt", 0.3],
        "clf__n_estimators": [300],
    },
    "HistGradientBoosting": {
        "clf__learning_rate": [0.03, 0.06, 0.1],
        "clf__max_leaf_nodes": [15, 31, 63],
        "clf__max_iter": [200, 400],
        "clf__l2_regularization": [0.0, 1.0, 5.0],
    },
}


def tune(name: str, model, X_tr, y_tr):
    """Optimise puis évalue en CV walk-forward (TimeSeriesSplit), sans mélanger le temps.

    Renvoie (modèle ajusté sur tout le train, score CV) — le score CV sert à choisir
    la famille de modèles, car une seule fenêtre de validation s'est révélée
    trompeuse sur ce jeu de données à forte dérive.
    """
    cv = TimeSeriesSplit(n_splits=3)
    space = SEARCH_SPACES.get(name)
    if space:
        search = RandomizedSearchCV(
            model, space, n_iter=6, cv=cv, scoring="average_precision",
            n_jobs=-1, random_state=config.RANDOM_STATE, refit=True,
        )
        search.fit(X_tr, y_tr)
        print(f"  {name}: meilleurs params {search.best_params_}")
        est, score = search.best_estimator_, float(search.best_score_)
    else:
        est = model.fit(X_tr, y_tr)
        score = float(
            cross_val_score(est, X_tr, y_tr, cv=cv,
                            scoring="average_precision", n_jobs=-1).mean()
        )
    print(f"  {name}: PR-AUC CV walk-forward = {score:.4f}")
    return est, score


def calibrate(model, X_va, y_va):
    """Calibration de Platt sur la validation.

    Sigmoïde plutôt qu'isotone : la dérive temporelle fait que les scores du test
    sortent de la plage vue en validation, et l'isotone les écrase alors en un
    bloc constant (ROC-AUC effondré à 0,5). Mesuré sur ce projet.
    """
    if FrozenEstimator is not None:
        try:
            return CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid").fit(X_va, y_va)
        except Exception as exc:  # pragma: no cover
            print(f"  calibration Platt impossible ({exc}), scores bruts")
    return model


def leak_demo(X_tr, y_tr, X_te, y_te) -> dict:
    """Même modèle AVEC duration, évalué sur la période de validation.

    On reste sur une période de même régime que l'entraînement : mesurer la fuite
    sur 2010 (autre régime) la rendrait invisible.
    """
    cols = config.FEATURES + config.LEAKY
    X_tr, X_te = X_tr[cols], X_te[cols]
    model = Pipeline([
        ("prep", build_preprocessor(scale=False, extra_numeric=tuple(config.LEAKY))),
        ("clf", HistGradientBoostingClassifier(
            learning_rate=0.06, max_iter=200, class_weight="balanced",
            random_state=config.RANDOM_STATE)),
    ])
    t0 = time.perf_counter()
    model.fit(X_tr, y_tr)
    s = evaluate.predict_proba(model, X_te)
    elapsed = time.perf_counter() - t0
    return {
        "pr_auc": round(float(evaluate.average_precision_score(y_te, s)), 4),
        "roc_auc": round(float(evaluate.roc_auc_score(y_te, s)), 4),
        "fit_seconds": round(elapsed, 1),
    }


def importance_table(model, X, y, n_repeats: int = 5) -> pd.DataFrame:
    r = permutation_importance(
        model, X, y, scoring="average_precision", n_repeats=n_repeats,
        random_state=config.RANDOM_STATE, n_jobs=-1,
    )
    return (
        pd.DataFrame({"feature": X.columns,
                      "importance": r.importances_mean,
                      "std": r.importances_std})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def main() -> dict:
    t_start = time.perf_counter()
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    config.MODELS.mkdir(parents=True, exist_ok=True)
    config.FIGURES.mkdir(parents=True, exist_ok=True)

    eda_summary = eda.run()

    print("\n== Préparation ==")
    raw = data.load_raw()
    X_all, y = data.clean(raw)  # X_all contient duration (démonstration de fuite)
    X = X_all[config.FEATURES]  # duration exclue du modèle de production
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = data.temporal_split(X, y)
    n_tr, n_va = len(X_tr), len(X_va)
    X_tr_all = X_all.iloc[:n_tr]
    X_va_all = X_all.iloc[n_tr:n_tr + n_va]
    print(f"  train={len(X_tr)} ({y_tr.mean():.1%} positifs)  "
          f"valid={len(X_va)} ({y_va.mean():.1%})  test={len(X_te)} ({y_te.mean():.1%})")
    print(f"  {len(config.FEATURES)} features | "
          f"eta={y_tr.mean():.3f} | et_v={y_va.mean():.3f} | et_t={y_te.mean():.3f}")

    print("\n== Modélisation (sélection par CV walk-forward sur train) ==")
    rows, val_scores = [], {}
    best_name, best_model, best_ap = None, None, -1.0
    for name, model in candidate_models().items():
        t0 = time.perf_counter()
        model, cv_score = tune(name, model, X_tr, y_tr)
        s = evaluate.predict_proba(model, X_va)
        ap = float(evaluate.average_precision_score(y_va, s))
        val_scores[name] = s
        rows.append({
            "model": name,
            "pr_auc_cv_walkforward": round(cv_score, 4),
            "pr_auc_val": round(ap, 4),
            "roc_auc_val": round(float(evaluate.roc_auc_score(y_va, s)), 4),
            "fit_seconds": round(time.perf_counter() - t0, 1),
        })
        print(f"  {name:<24} PR-AUC(val)={ap:.4f}  "
              f"ROC-AUC(val)={rows[-1]['roc_auc_val']:.4f}  ({rows[-1]['fit_seconds']}s)")
        if cv_score > best_ap:
            best_name, best_model, best_ap = name, model, cv_score

    comparison = pd.DataFrame(rows).sort_values("pr_auc_cv_walkforward", ascending=False)
    comparison.to_csv(config.RESULTS / "model_comparison.csv", index=False)

    print(f"\n== Meilleur modèle : {best_name} ==")
    calibrated = calibrate(best_model, X_va, y_va)
    s_va = evaluate.predict_proba(calibrated, X_va)

    val_metrics = evaluate.score_metrics(y_va, s_va, 0.5)
    threshold, thr_table = evaluate.tune_threshold(y_va, s_va)
    thr_table.to_csv(config.RESULTS / "threshold_curve.csv", index=False)
    # Règle opérationnelle annoncée dans la proposition : appeler le top 20 % du score.
    threshold_budget = float(np.quantile(s_va, 0.80))
    print(f"  seuil profit max = {threshold:.2f} | seuil budget top 20 % = {threshold_budget:.3f}")
    evaluate.plot_threshold_curves(y_va, s_va, thr_table, threshold, config.FIGURES)

    # Un seul passage sur le test.
    s_te = evaluate.predict_proba(calibrated, X_te)
    final = evaluate.metrics_at_rate(y_te, s_te, 0.20)
    profit_rule = evaluate.score_metrics(y_te, s_te, threshold)
    final.update({
        "model": best_name,
        "split": "temporal (15% fin de période)",
        "thresholding": "règle par rang : top 20 % du lot appelé",
        "lift_top_10pct": evaluate.lift_at(y_te, s_te, 0.10),
        "response_rate_top_10pct": evaluate.response_rate_at(y_te, s_te, 0.10),
        "lift_top_20pct": evaluate.lift_at(y_te, s_te, 0.20),
        "response_rate_top_20pct": evaluate.response_rate_at(y_te, s_te, 0.20),
        "baseline_response_rate": round(float(y_te.mean()), 4),
        "calls_avoided_pct": round(100 * (1 - 0.20), 1),
    })
    print(f"  test: PR-AUC={final['pr_auc']} ROC-AUC={final['roc_auc']} "
          f"P={final['precision']} R={final['recall']} lift@10%={final['lift_top_10pct']}x")

    lift = evaluate.lift_table(y_te, s_te)
    lift.to_csv(config.RESULTS / "lift_test.csv", index=False)

    scores = {best_name: s_te}
    for name in ("Régression logistique", "HistGradientBoosting"):
        if name in val_scores and name != best_name:
            m = candidate_models()[name].fit(X_tr, y_tr)
            scores[name] = evaluate.predict_proba(m, X_te)
    evaluate.plot_evaluation(y_te, scores, config.FIGURES, prefix="test")

    print("\n== Interprétabilité ==")
    imp = importance_table(calibrated, X_te, y_te)
    imp.to_csv(config.RESULTS / "feature_importance.csv", index=False)
    print(imp.head(10).to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 5.5))
    top = imp.head(15).iloc[::-1]
    ax.barh(top["feature"], top["importance"], xerr=top["std"], color="#2b7bba")
    ax.set(title="Importance par permutation (baisse de PR-AUC)", xlabel="Δ PR-AUC")
    fig.tight_layout()
    fig.savefig(config.FIGURES / "feature_importance.png", dpi=150)
    plt.close(fig)

    # Comparaison split aléatoire vs temporel (optimisme du hasard)
    print("\n== Contrôle : split aléatoire stratifié ==")
    (aX, ay), (bX, by), (cX, cy) = data.stratified_split(X, y)
    m_rand = tune(best_name, candidate_models()[best_name], aX, ay)[0]
    m_rand.fit(aX, ay)
    s_rand = evaluate.predict_proba(m_rand, cX)
    random_split = {
        "pr_auc": round(float(evaluate.average_precision_score(cy, s_rand)), 4),
        "roc_auc": round(float(evaluate.roc_auc_score(cy, s_rand)), 4),
    }
    print(f"  aléatoire: PR-AUC={random_split['pr_auc']} ROC-AUC={random_split['roc_auc']}")

    print("\n== Démonstration de la fuite (avec duration) ==")
    leak = leak_demo(X_tr_all, y_tr, X_va_all, y_va)
    print(f"  avec duration: PR-AUC={leak['pr_auc']} ROC-AUC={leak['roc_auc']} "
          f"(vs {final['pr_auc']} / {final['roc_auc']} sans)")

    metrics = {
        "eda": eda_summary,
        "best_model": best_name,
        "validation_split": val_metrics,
        "temporal_split": final,
        "temporal_split_profit_threshold": profit_rule,
        "thresholds": {"budget_top20": round(threshold_budget, 4),
                        "profit_max": round(threshold, 3)},
        "random_split_same_model": random_split,
        "leak_demo_with_duration": leak,
        "comparison": comparison.to_dict(orient="records"),
        "lift_test": lift.to_dict(orient="records"),
        "top_features": imp.head(10).to_dict(orient="records"),
        "runtime_seconds": round(time.perf_counter() - t_start, 1),
        "assumptions": {
            "value_per_conversion": config.VALUE_PER_CONVERSION,
            "cost_per_call": config.COST_PER_CALL,
        },
    }
    (config.RESULTS / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Modèle livré : réentraîné sur train + validation (toutes les données de dev),
    # avec les hyperparamètres sélectionnés et le seuil issu de la validation.
    deploy_model = clone(best_model).fit(
        pd.concat([X_tr, X_va]), pd.concat([y_tr, y_va])
    )
    joblib.dump(
        {"pipeline": deploy_model, "threshold": threshold_budget,
         "threshold_profit_max": threshold, "features": config.FEATURES,
         "trained_on": "train + validation (85% chronologique)"},
        config.MODELS / "best_model.joblib",
    )
    print(f"\n  modèle -> artifacts/models/best_model.joblib")
    print(f"  métriques -> artifacts/results/metrics.json")
    print(f"  durée totale {metrics['runtime_seconds']}s")
    return metrics


def write_report(metrics: dict) -> None:
    """Génère artifacts/results/report.md à partir des métriques calculées."""
    t, r = metrics["temporal_split"], metrics["random_split_same_model"]
    leak = metrics["leak_demo_with_duration"]
    val = metrics["validation_split"]
    eda = metrics["eda"]
    test_frac = 1 - config.TRAIN_FRAC - config.VALID_FRAC
    lines = [
        "# Rapport — ciblage de campagne (Bank Marketing)",
        "",
        f"Modèle retenu : **{metrics['best_model']}** "
        "(sélection par CV walk-forward, PR-AUC moyenne).",
        "",
        "## Protocole",
        f"- Split temporel : train {config.TRAIN_FRAC:.0%} / validation {config.VALID_FRAC:.0%} "
        f"/ test {test_frac:.0%} (fin de période).",
        "- `duration` exclue (fuite de données).",
        "- Seuil = règle métier « appeler le top 20 % du score » ; un seuil par profit "
        "max est aussi calculé.",
        "",
        "## Résultats sur le test temporel",
        "",
        "| Métrique | Valeur |",
        "|---|---|",
        f"| Taux de base (témoin humain) | {t['baseline_response_rate']:.1%} |",
        f"| PR-AUC | {t['pr_auc']:.3f} |",
        f"| ROC-AUC | {t['roc_auc']:.3f} |",
        f"| Précision @ top 20 % | {t['precision']:.1%} |",
        f"| Rappel @ top 20 % | {t['recall']:.1%} |",
        f"| Taux de succès top 10 % | {t['response_rate_top_10pct']:.1%} "
        f"(lift x{t['lift_top_10pct']}) |",
        f"| Taux de succès top 20 % | {t['response_rate_top_20pct']:.1%} "
        f"(lift x{t['lift_top_20pct']}) |",
        f"| Périmètre | top 20 % des clients (20 % d'appels) |",
        "",
        "## Comparaison des protocoles",
        "",
        f"- Split temporel : ROC-AUC {t['roc_auc']:.3f}, PR-AUC {t['pr_auc']:.3f}.",
        f"- Split aléatoire stratifié (même modèle) : ROC-AUC {r['roc_auc']:.3f}, "
        f"PR-AUC {r['pr_auc']:.3f} → l'écart mesure l'optimisme d'un split aléatoire "
        "sur des données à forte dérive temporelle.",
        f"- `duration` réintroduite, mesurée sur la période de validation : PR-AUC "
        f"{leak['pr_auc']:.3f} (ROC-AUC {leak['roc_auc']:.3f}) contre "
        f"{val['pr_auc']:.3f} sans (ROC-AUC {val['roc_auc']:.3f}) → ampleur de la fuite.",
        "",
        "## Dérive temporelle",
        f"- Taux de souscription de {min(eda['success_by_month'].values()):.1%} à "
        f"{max(eda['success_by_month'].values()):.1%} selon le mois ; le taux global "
        f"monte de ~2 % (mai 2008) à ~52 % (fin 2010) : changement de régime.",
        "- Conséquence : réentraîner fréquemment (fenêtre glissante) et surveiller "
        "les variables macro (`euribor3m`, `nr.employed`, `emp.var.rate`) en production.",
        "",
        "## Top 10 variables (importance par permutation)",
        "",
    ]
    for i, f in enumerate(metrics["top_features"], 1):
        lines.append(f"{i}. `{f['feature']}` ({f['importance']:.4f})")
    lines += [
        "",
        "## Recommandations",
        "- Cibler le top 20 % du score plutôt que la base entière.",
        "- Recalibrer le seuil à chaque nouvelle vague de campagne.",
        "- Ne jamais utiliser `duration` en production.",
        "",
        "Figures : `artifacts/figures/`. Métriques complètes : `artifacts/results/metrics.json`.",
    ]
    (config.RESULTS / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    metrics = main()
    write_report(metrics)
