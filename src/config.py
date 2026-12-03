"""Configuration centrale du projet (chemins, features, hypothèses métier)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = (
    ROOT / "bank+marketing" / "bank-additional" / "bank-additional" / "bank-additional-full.csv"
)

ARTIFACTS = ROOT / "artifacts"
FIGURES = ARTIFACTS / "figures"
MODELS = ARTIFACTS / "models"
RESULTS = ARTIFACTS / "results"

TARGET = "y"
# Colonne interdite au modèle de production : connue seulement après l'appel.
LEAKY = ["duration"]

RANDOM_STATE = 42

CATEGORICAL = [
    "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "poutcome",
]

# Features numériques après ingénierie (pdays est remplacé par pdays_days + drapeau).
NUMERIC = [
    "age", "campaign_capped", "previous", "pdays_days", "contacted_before",
    "month_num", "emp.var.rate", "cons.price.idx", "cons.conf.idx",
    "euribor3m", "nr.employed",
]

FEATURES = NUMERIC + CATEGORICAL

# Split temporel : les données sont ordonnées de mai 2008 à nov. 2010.
TRAIN_FRAC = 0.70
VALID_FRAC = 0.15  # le reste = test (fin de période)

# Hypothèses économiques de la campagne (à ajuster selon le contexte réel).
VALUE_PER_CONVERSION = 120.0  # marge nette espérée d'un dépôt souscrit (€)
COST_PER_CALL = 15.0          # coût complet d'un appel sortant (€)
