# EXP-005 — MNIST (pilote sur sous-échantillon) · Protocole pré-inscrit

> Statut : protocole figé avant exécution (charte, règle 5).
> Script : `run.py` · Résultats : `RESULTS.md` · Inscrit au registre : EXP-005.
> Reproduction des travaux antérieurs avec données, code et paramètres versionnés.

## Hypothèse (formulée avant tout test)

**H** : sur un pilote MNIST en sous-échantillon, des caractéristiques issues
de la dynamique Code 8 appliquée aux images réduites en 8×8 apportent de
l'information discriminante **au-delà** de statistiques triviales de budget
égal, mesuré en exactitude avec une tête de classification identique.

Cette hypothèse est modeste : il ne s'agit **pas** de prétendre compétitivité
avec les réseaux convolutifs, mais de tester si la dynamique ajoute quoi que
ce soit à budget contrôlé.

## Données

- MNIST (npz : 60 000 train / 10 000 test), **pilote** : 2 000 train / 1 000 test, graine 42.
- Images 28×28 réduites en 8×8 par moyennage par blocs, normalisées [−1, 1].

## Méthode

| Élément | CODE 8 (exposé) | Référence (budget égal) | Contexte (non comparé) |
|---|---|---|---|
| Caractéristiques | état de la dynamique `step` (6 itérations) sur le champ 8×8 : moyennes par ligne et par colonne (16 valeurs) | moyennes par ligne et par colonne de l'image brute 8×8 (16 valeurs) | régression softmax sur les 784 pixels bruts |
| Tête | régression softmax numpy, mêmes hyperparamètres (lr 0,5, 200 itérations, descente complète) | idem | idem |

## Métrique et critère de décision (annoncés avant l'exécution)

- Métriques : exactitude (primaire) et exactitude équilibrée (secondaire).
- Succès annoncé si exactitude(CODE 8) > exactitude(référence) + 1 point.
- Sinon : **résultat négatif conservé** (règle 4).

## Limites connues à l'avance

- Pilote sur 2 000 images : aucun jugement de supériorité générale possible.
- Réduction 8×8 destructive : les caractéristiques dynamiques partent d'une
  information très compressée ; le contexte (pixels bruts) le quantifiera.

## Acquisition des données

`run.py` attend le fichier `mnist.npz` (format Keras : x_train, y_train,
x_test, y_test) en argument :

```bash
python run.py /chemin/vers/mnist.npz
```

Source possible : `https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz`.
