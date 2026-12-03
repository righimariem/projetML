"""Scoring d'un fichier CSV avec le modèle exporté.

Usage :
    python -m src.predict chemin/vers/clients.csv [--top 0.2]

Le CSV doit avoir le même format que le dataset d'origine (`;`, colonnes brutes).
La décision est prise **par rang** (« appeler les 20 % mieux scorés ») : les
probabilités sont gonflées par `class_weight='balanced'` et ne servent qu'à
trier les clients.
"""

from __future__ import annotations

import argparse

import joblib
import pandas as pd

from . import config, data


def score(path: str, top: float = 0.20) -> pd.DataFrame:
    bundle = joblib.load(config.MODELS / "best_model.joblib")
    raw = pd.read_csv(path, sep=";")
    X, _ = data.clean(raw)
    proba = bundle["pipeline"].predict_proba(X[bundle["features"]])[:, 1]

    out = (
        pd.DataFrame({"proba_souscription": proba.round(4)})
        .sort_values("proba_souscription", ascending=False)
        .reset_index(drop=True)
    )
    n_call = max(int(len(out) * top), 1)
    out["rang"] = out.index + 1
    out["appeler"] = (out["rang"] <= n_call).astype(int)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scorer des clients (Bank Marketing)")
    parser.add_argument("csv", help="fichier CSV au format du dataset")
    parser.add_argument("--top", type=float, default=0.20,
                        help="fraction des clients à appeler (défaut 0,20)")
    args = parser.parse_args()

    result = score(args.csv, args.top)
    cols = ["rang", "proba_souscription", "appeler"]
    print(result[cols].head(20).to_string(index=False))
    print(f"\n{int(result['appeler'].sum())} clients à appeler sur {len(result)} "
          f"(top {args.top:.0%} du score)")
