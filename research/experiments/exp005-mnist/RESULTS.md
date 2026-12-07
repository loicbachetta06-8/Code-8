# EXP-005 — MNIST (pilote) · Résultats

> Exécution : 7 décembre 2026 · Script : `run.py` (pilote 2 000 train / 1 000 test, graine 42)
> Protocole pré-inscrit : `PROTOCOL.md` · Statut registre : EXP-005

## Résultats mesurés

| Variante | Exactitude | Exactitude équilibrée |
|---|---|---|
| **CODE 8** (état de la dynamique après 6 pas, moyennes lignes/colonnes) | 0,5410 | 0,5345 |
| Référence brute (moyennes lignes/colonnes de l'image 8×8) | 0,5860 | 0,5793 |
| Contexte (régression softmax sur 784 pixels bruts) | 0,8840 | 0,8815 |

## Lecture au regard du critère annoncé

- **Critère de succès annoncé : NON ATTEINT.** 0,541 < 0,586 + 1 point.
  La dynamique **dégrade** l'information discriminante par rapport aux
  moyennes brutes à budget égal (−4,5 points).
- Le contexte quantifie l'écart : la réduction 8×8 + 16 caractéristiques
  sacrifie l'essentiel de l'information (0,88 → ~0,55), et la dynamique
  n'en récupère rien — elle agit ici comme un lissage supplémentaire.

## Ce que ce résultat négatif établit (règle 4)

1. La dynamique Code 8, appliquée comme simple extracteur de
   caractéristiques sur des champs 8×8 compressés, **n'apporte pas** de
   gain discriminant sur ce pilote. Cette voie d'usage est abandonnée
   telle quelle.
2. Cohérent avec EXP-006 (SKAB, défavorable) : deux jeux réels
   indépendants convergent. Le signal positif d'EXP-004 reste confiné aux
   anomalies synthétiques fortes.
3. Hypothèses restantes à tester (protocoles futurs séparés, préinscrits) :
   dynamique sur champs non compressés, usage comme régularisateur
   structurel plutôt qu'extracteur, ou abandon de la prétention de
   classification au profit des usages génératifs (art, textures,
   heightmaps) où le moteur est déjà démontré.

## Reproduction

```bash
pip install -e .
python research/experiments/exp005-mnist/run.py /chemin/vers/mnist.npz
```

Source des données : `https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz`.
Sortie attendue : 0,5410 / 0,5860 / 0,8840, critère NON ATTEINT (déterministe).
