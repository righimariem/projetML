# Ciblage d'une campagne de télémarketing bancaire

Prédire quels clients sont susceptibles de souscrire un dépôt à terme, pour
prioriser les appels sortants. Dataset : *Bank Marketing* (UCI, Moro, Cortez &
Rita, 2014), fichier `bank+marketing/bank-additional/bank-additional/bank-additional-full.csv`
(41 188 lignes, 11,3 % de souscriptions).

## Démarrage

```bash
pip install -r requirements.txt
python -m src.train          # EDA + modélisation + évaluation + rapport
```

Sorties :

- `artifacts/results/report.md` — rapport chiffré (généré par le script)
- `artifacts/results/metrics.json` — toutes les métriques
- `artifacts/results/model_comparison.csv`, `lift_test.csv`, `feature_importance.csv`
- `artifacts/figures/` — EDA, ROC/PR/lift, seuil, importances
- `artifacts/models/best_model.joblib` — pipeline prêt à scorer

Scorer un fichier au même format que le dataset :

```bash
python -m src.predict chemin/clients.csv            # top 20 % du score
python -m src.predict chemin/clients.csv --top 0.1  # top 10 %
```

## Structure

| Fichier | Rôle |
|---|---|
| `src/config.py` | chemins, listes de features, hypothèses économiques |
| `src/data.py` | chargement, features dérivées, splits temporel et stratifié |
| `src/eda.py` | figures d'exploration (5 graphiques) |
| `src/train.py` | pipelines, sélection de modèle, seuil, évaluation, rapport |
| `src/evaluate.py` | métriques, lift, profit, courbes |
| `src/predict.py` | scoring d'un CSV avec le modèle exporté |

## Méthodologie

1. **`duration` exclue.** La durée de l'appel n'est connue qu'après l'appel :
   l'inclure produit un score irréaliste. Le script la réintroduit exprès pour
   chiffrer la fuite (sur la période de validation : PR-AUC 0,46 avec contre
   0,19 sans, ROC-AUC 0,83 contre 0,65).
2. **Split chronologique** 70 / 15 / 15 (les données vont de mai 2008 à nov.
   2010 et les indicateurs macro sont des marqueurs de période).
3. **Sélection du modèle par CV walk-forward** (`TimeSeriesSplit`, PR-AUC),
   puis **un seul** passage sur le test.
4. **Décision par rang** : « appeler le top 20 % du score ». `class_weight='balanced'`
   gonfle les probabilités, et la dérive rend un seuil fixe fragile ; on ne garde
   donc que l'ordre des scores. Un seuil par profit maximal (`120 €` par
   souscription, `15 €` par appel) est calculé à titre de diagnostic.
5. Pas d'imputation : les `"unknown"` sont une modalité explicite, et
   `pdays = 999` devient `pdays_days = -1` + drapeau `contacted_before`.

## Résultats obtenus

| Protocole | PR-AUC | ROC-AUC | Lift top 10 % |
|---|---|---|---|
| Test temporel (2010) | 0,449 | 0,565 | ×1,34 |
| Split aléatoire stratifié | 0,463 | 0,804 | — |
| Taux de base du test | 0,385 | — | — |

Sur le test temporel, en appelant 20 % du fichier : 45,5 % de réussite contre
38,5 % en appelant tout le monde (rappel 23,6 % des souscriptions).

**Limite principale, mesurée** : le taux de souscription passe de 2,1 % (mai
2008) à 52 % (fin 2010). Un modèle entraîné sur 2008-2009 ne classe plus que
faiblement les clients de 2010 (ROC-AUC 0,565) alors qu'il atteint 0,804 sur un
split aléatoire. Conséquence opérationnelle : réentraînement fréquent sur
fenêtre glissante, surveillance de `euribor3m`, `nr.employed` et
`emp.var.rate`, et recalibrage du seuil à chaque vague.

Variables les plus utiles (importance par permutation) : `pdays_days`,
`nr.employed`, `month`, `emp.var.rate`, `cons.conf.idx`.

## Citation

Moro, S., Cortez, P., & Rita, P. (2014). *A Data-Driven Approach to Predict the
Success of Bank Telemarketing*. Decision Support Systems, 62, 22-31.
