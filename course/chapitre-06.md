# Chapitre 6 — Aller plus loin : faire le vôtre

> Objectif : sortir du cadre — palette personnelle, art piloté par le
> modèle de neurones, et publier votre propre variante.

## 6.1 Créer sa palette : votre signature visuelle

La palette par défaut (cosinus doré) donne le style « Code 8 ». Pour un
style à vous, remplacez la table de couleurs. Exemple : une palette
hivernale par interpolation de points de contrôle :

```python
import numpy as np
from code8 import heightmap, colorize_heightmap  # colorize = palette par défaut
from code8.art import save_png

def palette_glace(e):
    """e : tableau [0,1] → RGB."""
    stops = np.array([
        [12, 20, 44],     # nuit polaire
        [40, 80, 120],    # glace sombre
        [140, 190, 210],  # glace claire
        [245, 250, 255],  # neige
    ])
    xs = np.linspace(0, 1, len(stops))
    return np.stack([np.interp(e, xs, stops[:, k]) for k in range(3)], -1).astype(np.uint8)

e = heightmap(size=512, seed=7, tileable=True).astype(float) / 65535
save_png("mon-style.png", palette_glace(e))
```

Règle : 4 à 7 arrêts de couleur, du sombre au clair, et **la même palette
sur toute une série** (chapitre 4). La palette est l'élément le plus
« signature » après la graine.

## 6.2 L'art piloté par le modèle de neurones

Le package contient un vrai réseau (`FractalCode8Model`). On peut laisser
ses sorties composer l'image : chaque sortie du réseau devient un
paramètre de la scène.

```python
import numpy as np
from code8 import FractalCode8Model, parallax
from code8.art import save_png

model = FractalCode8Model(depth=2, lr=0.5, seed=11)
x = np.random.default_rng(0).standard_normal((8, 8))
model.fit(x, np.tanh(x), epochs=5)
w = model.mixing  # 8 valeurs apprises par le réseau
n_layers = 3 + int(abs(w).argmax()) % 3   # 3 à 5 couches décidées par le réseau
depth = 6 + int(abs(w).sum() * 100) % 8   # profondeur décidée par le réseau

save_png("art-par-reseau.png", parallax(width=1024, height=512,
                                        depth=depth, seed=11, n_layers=n_layers))
```

Le réseau, entraîné depuis votre graine, **choisit** la composition. Vous
curatez : c'est une collaboration, et un vrai sujet d'œuvre (« cette série
a été composée par un réseau SU(3) »).

## 6.3 Publier votre variante

Le moteur est un ensemble de fonctions pures — détournables :

- remplacer `sin` par `sin + 0.3·sin(2·)` dans le champ initial (harmoniques)
- changer la matrice : d'autres groupes (SU(2) → matrices de Pauli)
- animer : `depth` croissant image par image → vidéo du chaos se pliant
  (ffmpeg assemble les PNG en MP4)

Si votre variante est générique et utile : publiez-la (fork GitHub, ou
votre propre package PyPI dans le respect de la licence CC BY-NC-SA).

## 6.4 Et après ?

- Montrez vos créations (issues du dépôt, réseaux)
- Contribuez : les PR qui ajoutent des palettes, des générateurs, des
  tests sont bienvenues
- Le projet reste ouvert : la recherche (papier, benchmarks) et les
  applications sont des terres vierges

## 6.5 Exercice final

Combinez tout : une palette à vous (6.1), une série de 6 pièces (4.5)
dont la composition est décidée par le réseau (6.2), publiée sur votre
boutique du chapitre 5 avec certificats. C'est le projet de fin de cours —
et votre premier produit entièrement signé.

*Chapitre 6 — © 2026 Loïc Bachetta, CC BY-NC-SA 4.0.*
