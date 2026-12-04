# Chapitre 1 — Ta première œuvre en 15 minutes

> Objectif de ce chapitre : partir de zéro et obtenir une image que tu as
> « créée » — c'est-à-dire choisie — avant la fin du chapitre. Aucune
> connaissance en maths ou en art génératif n'est requise.

## 1.1 Ce que tu vas fabriquer

À la fin de ce chapitre, tu auras produit une image comme celles du dossier
`examples/` du dépôt : des volutes colorées, des lignes qui s'entrelacent,
un objet abstrait unique. Et surtout, tu sauras la **reproduire à
l'identique** et la **faire varier** à volonté.

Le principe tient en une phrase : *on ne dessine pas l'image, on choisit un
nombre — la graine — et un algorithme chaotique fait le reste.*

## 1.2 Installation

Il te faut Python 3.10 ou plus. Dans un terminal :

```bash
git clone https://github.com/loicbachetta06-8/Code-8.git
cd Code-8
pip install .
```

Vérifie que tout fonctionne :

```bash
code8 art --size 512 --seed 42 --out essai.png
```

Un fichier `essai.png` vient d'apparaître. Ouvre-le. C'est ta première œuvre.

## 1.3 Les trois boutons de la machine

Le générateur n'a que trois réglages. C'est tout — et c'est suffisant pour
des milliers d'œuvres différentes.

### La graine (`seed`)

Un nombre entier, n'importe lequel. Il détermine un léger bruit initial,
invisible à l'œil, mais que la dynamique va **amplifier** jusqu'à donner une
image complètement différente. Deux propriétés essentielles :

- **Déterministe** : la graine 42 donnera *toujours* la même image, sur ta
  machine comme sur celle d'un acheteur, dans dix ans comme aujourd'hui.
- **Sensible** : la graine 41 et la graine 43 n'ont *rien* à voir.

C'est exactement le comportement d'un système chaotique — et c'est ce qui
fait de la graine une **signature** : ton œuvre n° 42 est vérifiable par
n'importe qui, gratuitement, en relançant le programme.

### La profondeur (`depth`)

Le nombre d'itérations de la dynamique. Trop peu (1–2), l'image reste proche
des ondes initiales : douce, régulière. Vers 8–12, les replis fractals
apparaissent. Au-delà de 20, le chaos domine et l'image devient dense,
presque bruitée. Règle pratique : commence à 8, ajuste selon ton goût.

### La taille (`size`)

512 px pour explorer vite, 1024–2048 px pour imprimer. Le rendu est
indépendant de la taille : la même graine donne la *même œuvre* à toutes
résolutions (l'image est recalculée, pas agrandie).

## 1.4 Expérience : trente secondes pour comprendre le chaos

Lance ces trois commandes et regarde les trois images côte à côte :

```bash
code8 art --seed 7  --depth 2  --out d2.png
code8 art --seed 7  --depth 8  --out d8.png
code8 art --seed 7  --depth 16 --out d16.png
```

Même graine, profondeurs croissantes : tu vois la **même structure de fond**
se plier de plus en plus finement. C'est la signature d'une dynamique
chaotique : chaque itération *étire et replie* l'espace des couleurs, un
peu comme un pâtissier plie une pâte feuilletée — sauf qu'ici les « plis »
sont des frontières de couleur.

Maintenant change la graine :

```bash
code8 art --seed 8  --depth 8  --out autre.png
```

Rien à voir avec les précédentes. C'est la **sensibilité aux conditions
initiales** : le petit bruit initial (±5 %) est amplifié à chaque itération.

## 1.5 En Python : le même geste, en trois lignes

Le CLI est un raccourci. Le vrai outil est la bibliothèque :

```python
from code8 import generate_art

generate_art("mon-oeuvre.png", size=1024, seed=42, depth=8)
```

Et pour fabriquer une **série** — le début d'un vrai travail d'artiste :

```python
from code8 import generate_art

for seed in [3, 14, 15, 92, 65]:
    generate_art(f"serie/oeuvre-{seed}.png", size=2048, seed=seed, depth=10)
```

Cinq œuvres en haute résolution, cohérentes (même profondeur, même style),
numérotées par leur graine. Tu viens de créer une collection.

## 1.6 Ce que tu as appris

- Une œuvre = une graine + une profondeur + une taille. Rien d'autre.
- La graine est une signature reproductible, pas un simple réglage.
- La profondeur contrôle le degré de chaos (pliage).
- La dynamique chaotique fait le travail artistique : toi, tu choisis.

## 1.7 Exercice (avant le chapitre 2)

1. Génère 10 images avec des graines de ton choix, profondeur 8.
2. Garde les 3 que tu préfères. Note leurs graines.
3. Pour chacune, régénère-la en profondeur 4 et en profondeur 12.
   Question : ta préférence dépend-elle de la graine ou de la profondeur ?

Au chapitre 2, on ouvre le capot : ce que fait *vraiment* la matrice 8×8,
pourquoi elle ne peut pas « exploser », et comment 64 nombres par pixel
deviennent une image.

---
*Chapitre 1 du cours « Créer de l'art fractal avec les symétries SU(3) ».
Code sous licence CC BY-NC-SA 4.0 — © 2026 Loïc Bachetta.*
