# EXP-004 — Anomalies synthétiques · Résultats

> Exécution : 7 décembre 2026 · Script : `run.py` (graines 42/43, déterministe)
> Protocole pré-inscrit : `PROTOCOL.md` · Statut registre : EXP-004

## Résultats mesurés

| Variante | AUC ROC (test, 1 000 échantillons) |
|---|---|
| **CODE 8** (énergie de la trajectoire dynamique, 8 caractéristiques) | **0,8443** |
| Référence brute (statistiques du champ initial, 8 caractéristiques) | 0,7510 |

## Lecture au regard du critère annoncé

- **Critère de succès annoncé : NON ATTEINT.** AUC(CODE 8) = 0,844 < 0,90.
  Conformément au protocole, ce n'est pas un succès.
- **Signal positif secondaire, non annoncé à l'avance** : les caractéristiques
  issues de la dynamique dépassent la référence de budget égal de +9,3 points
  d'AUC (0,844 vs 0,751). Ce signal ne constitue pas une validation ; il
  indique que la réponse dynamique porte de l'information que les statistiques
  brutes ne capturent pas, sur ce jeu synthétique.

## Conditions de réussite et limites

- Les anomalies injectées sont des spikes localisés ; la dynamique amortit
  partiellement leur signature, ce qui explique la valeur inférieure à 0,90.
- Voies à explorer (protocoles futurs à préinscrire séparément) : anomalies
  structurelles plutôt que ponctuelles, caractéristiques incluant la
  dérivée de l'énergie, seuils calibrés par familles d'anomalies.
- **Transfert aux données réelles non prétendu** : l'expérience EXP-006
  (SKAB) a donné un résultat défavorable ; ce résultat synthétique ne le
  contredit pas.

## Reproduction

```bash
pip install -e .
python research/experiments/exp004-anomalies/run.py
```

Sortie attendue : AUC 0,8443 / 0,7510, critère NON ATTEINT (déterministe).
