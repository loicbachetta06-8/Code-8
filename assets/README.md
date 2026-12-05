# Landscape Assets Pack — Code 8 Terrains Vol. 1

Assets de paysages générés par le Code 8, **reproductibles par graine** :
deux familles, les deux plus demandées par les développeurs de jeux.

## 1. Heightmaps de terrain (importables Unity / Unreal / Godot)

Fichiers : `heightmap-101.png`, `heightmap-202.png`, `heightmap-303.png`
- 512×512 px, niveaux de gris **16 bits** (format attendu par les importateurs de terrain)
- **Tuilables** : bords raccordés exactement → terrains infinis
- Aperçus colorés (océan → plaine → montagne enneigée) générables avec `colorize_heightmap`
- Usage : terrain walkable, monde ouvert, îles, cartes stratégiques

```bash
code8 heightmap --size 1024 --seed 42 --tileable --out terrain.png
```

## 2. Fonds parallaxe pour jeux 2D

Fichiers : `parallax-seed55.png`, `parallax-seed77.png`
- 1024×512 px, RGB, style synthwave (ciel dégradé, soleil, crêtes en couches)
- **Périodiques en X** : scrolling horizontal sans coupure
- Couches séparables à la demande (fichier multi-couches ou calques PNG)
- Usage : side-scrollers, plateformers, shoot'em up, menus

```bash
code8 parallax --width 2048 --height 1024 --seed 7 --layers 5 --out fond.png
```

## Proposition commerciale

| Offre | Contenu | Prix indicatif |
|---|---|---|
| Pack Terrains Vol. 1 | 3 heightmaps tuilables 16 bits + aperçus colorés | 7,99 € |
| Pack Fonds 2D | 5 fonds parallaxe 2048 px + calques | 9,99 € |
| Pack Complet | Terrains + fonds + outil de génération (licence commerciale) | 24,99 € |

Plateformes : itch.io (le plus simple pour démarrer), Fab/Unity Asset Store
(pour les heightmaps), Fiverr (génération à la demande : "votre terrain en 24 h").

## Reproductibilité = argument de vente

Un moteur mathématique unique (ni bruit procédural standard, ni IA
générative), des assets signés par graine : l'acheteur peut régénérer,
vérifier, et vous pouvez produire des variantes à l'infini ("Vol. 2",
"Vol. 3"...) sans travail artistique supplémentaire.

Licence : © 2026 Loïc Bachetta — CC BY-NC-SA 4.0 en public ;
licence commerciale obligatoire pour intégration dans un jeu vendu
(contact : loicbachetta06@gmail.com).
