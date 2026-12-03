"""Chargement, nettoyage et découpage du dataset Bank Marketing."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config

MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}


def load_raw(path=config.DATA_FILE) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";")
    return df


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Renvoie (features engineering, cible binaire 0/1).

    - `pdays == 999` signifie « jamais contacté » : on crée `pdays_days` (-1 si
      jamais contacté) + un drapeau explicite, plus parlant qu'un sentinelle.
    - `campaign` est plafonnée (queue très longue, valeurs extrêmes peu fiables).
    - `month` est dupliquée en ordinal `month_num` pour capter la saisonnalité.
    """
    df = df.copy()
    y = (df[config.TARGET].astype(str).str.strip().str.lower() == "yes").astype(int)

    df["campaign_capped"] = df["campaign"].clip(upper=8).astype(int)
    df["contacted_before"] = (df["pdays"] != 999).astype(int)
    df["pdays_days"] = df["pdays"].where(df["pdays"] != 999, -1).astype(int)
    df["month_num"] = df["month"].map(MONTHS).astype(int)

    X = df[config.FEATURES + config.LEAKY]
    return X, y


def temporal_split(X: pd.DataFrame, y: pd.Series, train_frac: float = config.TRAIN_FRAC,
                   valid_frac: float = config.VALID_FRAC):
    """Split chronologique par position (le dataset est trié par date)."""
    n = len(X)
    n_train = int(n * train_frac)
    n_valid = int(n * valid_frac)
    parts = slice(0, n_train), slice(n_train, n_train + n_valid), slice(n_train + n_valid, n)
    return [(X.iloc[s], y.iloc[s]) for s in parts]


def stratified_split(X: pd.DataFrame, y: pd.Series):
    """Split aléatoire stratifié 70/15/15, pour mesurer l'optimisme du hasard."""
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=config.RANDOM_STATE
    )
    X_va, X_te, y_va, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=config.RANDOM_STATE
    )
    return (X_tr, y_tr), (X_va, y_va), (X_te, y_te)


def summarize(df: pd.DataFrame, y: pd.Series) -> dict:
    return {
        "n_rows": int(len(df)),
        "n_features": int(len(config.FEATURES)),
        "n_positive": int(y.sum()),
        "positive_rate": round(float(y.mean()), 4),
        "unknown_counts": {
            c: int((df[c] == "unknown").sum())
            for c in ["default", "education", "housing", "loan", "job", "marital"]
        },
    }
