# EXP-004 — Anomalies synthétiques · Protocole pré-inscrit

> Statut : protocole figé avant exécution (charte, règle 5).
> Script : `run.py` · Résultats : `RESULTS.md` · Inscrit au registre : EXP-004.

## Hypothèse (formulée avant tout test)

**H** : des échantillons générés dans le bassin de la dynamique Code 8
(8×8, pas `step` de `code8.generator`), avec anomalies localisées injectées,
sont séparables par des caractéristiques extraites de la **réponse
dynamique** (énergie de la trajectoire), avec des performances au moins
égales à celles d'une référence de budget égal (statistiques brutes du
champ initial), mesurées par l'AUC ROC.

## Données

- Génération déterministe, graines 42 (entraînement) et 43 (test).
- Normaux : champ initial N(0, 0.1²) 8×8, 30 itérations de `step`, bruit N(0, 0.02²).
- Anomalies : échantillon normal + 4 cellules aléatoires fixées à ±(0.8 ± 0.1).
- Entraînement : 800 normaux. Test : 500 normaux + 500 anomalies (équilibré).

## Méthode

| Élément | CODE 8 (exposé) | Référence (budget égal) |
|---|---|---|
| Caractéristiques | énergie e_t = mean(v_t²) de la trajectoire `step` pour t = 1..8 | 8 statistiques brutes du champ (moyenne, écart-type, moments, extrêmes, quartiles, dispersion par ligne) |
| Scoring | Mahalanobis diagonal ajusté sur les normaux d'entraînement | idem |

## Métrique et critère de décision (annoncés avant l'exécution)

- Métrique unique : **AUC ROC** sur le jeu de test.
- Succès annoncé si AUC(CODE 8) ≥ 0,90 **et** AUC(CODE 8) ≥ AUC(référence) − 0,01.
- Tout autre issue est un **résultat négatif conservé** (règle 4) : il
  délimite les conditions de réussite plutôt qu'il ne refute la démarche.

## Limites connues à l'avance

- Anomalies synthétiques fortes (spikes) : le transfert à des données réelles
  n'est pas prétendu (cf. EXP-006, SKAB, résultat défavorable).
- Scoring gaussien diagonal : volontairement simple, identique des deux côtés.
