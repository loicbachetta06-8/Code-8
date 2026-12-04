# Chapitre 2 — Sous le capot : la machine à plier l'espace

> Prérequis : chapitre 1. Objectif : comprendre *pourquoi* l'algorithme
> produit des images, pour pouvoir le détourner au chapitre 6.

## 2.1 Soixante-quatre nombres par pixel

Oubliez les images « faites de pixels qui contiennent une couleur ». Ici,
chaque pixel contient un **état** : une matrice 8×8, soit 64 nombres réels.
On peut la voir comme 8 petits vecteurs de 8 composantes.

Au départ, cet état est fabriqué à partir des coordonnées du pixel :

```python
v[i, j] = sin((i+1)·x + (j+1)·y)
```

64 ondes de fréquences 1 à 8, croisées. Un pixel voisin a un état presque
identique — c'est ce que le chaos va exploiter.

## 2.2 La matrice A : une rotation qui ne peut pas exploser

Le cœur du générateur est la matrice d'évolution 8×8 :

```python
A[i, j] = somme des constantes de structure SU(3) f_mij
```

Deux propriétés décident de tout :

- **Antisymétrie** (A^T = −A) : les valeurs propres de A sont imaginaires
  pures → A agit comme des **rotations**. Aucune direction n'est amplifiée.
- Elle vient des constantes de structure de SU(3), le groupe de symétrie
  des 8 gluons de la physique des particules — d'où le nom « Code 8 ».

## 2.3 tanh : le pliage

À chaque itération :

```python
v ← tanh(A·v / φ + attraction)
```

Trois ingrédients :

1. **A·v** fait tourner l'état (le mélange des 8 vecteurs)
2. **l'attraction** `(H − total)/8` tire la somme des vecteurs vers une
   cible d'homéostasie H — le système cherche un équilibre sans jamais
   s'y installer (à cause de la rotation)
3. **tanh** écrase tout dans [−1, 1] et **plie** : les valeurs qui sortent
   du tube sont rabattues vers les bords, en douceur

Itéré de nombreuses fois, ce trio *étire, tourne, plie* — la recette
universelle du chaos, la même que pour les ensembles de Julia. Deux pixels
voisins finissent par diverger : les frontières de couleurs apparaissent.

## 2.4 La palette : du nombre à la couleur

Après `depth` itérations, on résume l'état par 8 nombres (la somme des
vecteurs) et on prend les trois premiers comme canaux R, V, B :

```python
c_k = 0.5 + 0.5·cos(2π·(total_k·0.6·φ + k/3))
```

La palette cosinus est continue et périodique ; multipliée par φ (nombre
d'or), elle se décale de façon non répétitive — pas d'effet « arc-en-ciel
bandé ».

## 2.5 Preuve par le code : 20 lignes suffisent

Tout le générateur tient dans une boucle :

```python
import numpy as np

PHI = (1 + np.sqrt(5)) / 2
# ... A et H construits une fois (voir code8/generator.py)

def step(v):
    rot = np.einsum("ij,...jk->...ik", A, v)
    total = v.sum(axis=-2)
    delta = (H - total) / 8
    return np.tanh(rot / PHI + delta[..., None, :])
```

Le reste (field initial, palette, PNG) est de l'habillage.

## 2.6 Exercices

1. Remplacez `PHI` par `2.0` dans `step` et régénérez la graine 42.
   L'image change-t-elle beaucoup ? Pourquoi ?
2. Mettez `depth=1` : retrouvez-vous les ondes du champ initial ?
3. (Avancé) Affichez `total` en niveaux de gris pour depth = 1, 4, 8.
   Où les frontières se forment-elles en premier ?

*Chapitre 2 — © 2026 Loïc Bachetta, CC BY-NC-SA 4.0.*
