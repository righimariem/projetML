# Rapport — ciblage de campagne (Bank Marketing)

Modèle retenu : **Régression logistique** (sélection par CV walk-forward, PR-AUC moyenne).

## Protocole
- Split temporel : train 70% / validation 15% / test 15% (fin de période).
- `duration` exclue (fuite de données).
- Seuil = règle métier « appeler le top 20 % du score » ; un seuil par profit max est aussi calculé.

## Résultats sur le test temporel

| Métrique | Valeur |
|---|---|
| Taux de base (témoin humain) | 38.5% |
| PR-AUC | 0.449 |
| ROC-AUC | 0.565 |
| Précision @ top 20 % | 45.5% |
| Rappel @ top 20 % | 23.6% |
| Taux de succès top 10 % | 51.4% (lift x1.34) |
| Taux de succès top 20 % | 45.5% (lift x1.18) |
| Périmètre | top 20 % des clients (20 % d'appels) |

## Comparaison des protocoles

- Split temporel : ROC-AUC 0.565, PR-AUC 0.449.
- Split aléatoire stratifié (même modèle) : ROC-AUC 0.804, PR-AUC 0.463 → l'écart mesure l'optimisme d'un split aléatoire sur des données à forte dérive temporelle.
- `duration` réintroduite, mesurée sur la période de validation : PR-AUC 0.461 (ROC-AUC 0.831) contre 0.187 sans (ROC-AUC 0.647) → ampleur de la fuite.

## Dérive temporelle
- Taux de souscription de 6.4% à 50.5% selon le mois ; le taux global monte de ~2 % (mai 2008) à ~52 % (fin 2010) : changement de régime.
- Conséquence : réentraîner fréquemment (fenêtre glissante) et surveiller les variables macro (`euribor3m`, `nr.employed`, `emp.var.rate`) en production.

## Top 10 variables (importance par permutation)

1. `pdays_days` (0.0790)
2. `nr.employed` (0.0686)
3. `month` (0.0196)
4. `emp.var.rate` (0.0125)
5. `cons.conf.idx` (0.0089)
6. `contact` (0.0060)
7. `job` (0.0037)
8. `poutcome` (0.0027)
9. `day_of_week` (0.0027)
10. `campaign_capped` (0.0005)

## Recommandations
- Cibler le top 20 % du score plutôt que la base entière.
- Recalibrer le seuil à chaque nouvelle vague de campagne.
- Ne jamais utiliser `duration` en production.

Figures : `artifacts/figures/`. Métriques complètes : `artifacts/results/metrics.json`.
