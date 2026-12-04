# Plan de formation — « Créer de l'art fractal avec les symétries SU(3) »

Positionnement : cours pratique, du zéro à la première œuvre vendue.
Format : 6 modules, ~4 h de contenu (vidéo) ou ebook (~120 pages).
Public : artistes génératifs, développeurs Python débutants, curieux des maths.
Prix indicatif : 29–49 € (Gumroad / Udemy).

> **Statut : les 6 chapitres sont rédigés** (chapitre-01.md … chapitre-06.md),
> avec exercices et livrables. Reste à produire : mise en page ebook et/ou
> enregistrement vidéo.

## Module 1 — Premier rendu en 15 minutes
- Installation (`pip install code8-fractal`)
- Ta première œuvre : `generate_art("essai.png", seed=42)`
- Comprendre graine / profondeur / taille
- **Livrable : 3 œuvres personnelles exportées en PNG**

## Module 2 — Comment ça marche (sans douleur)
- L'état 8×8 : pourquoi 64 nombres par pixel
- La matrice antisymétrique : une rotation qui ne diverge jamais
- `tanh` : le pliage qui crée les replis fractals
- La palette cosinus et le nombre d'or
- Démonstration : mêmes maths en Python et en JavaScript (la galerie web)

## Module 3 — Maîtriser les paramètres
- Profondeur : 2 (vagues) → 20 (chaos dense)
- Le domaine de coordonnées : zoomer dans la structure
- Textures sans couture (`tileable=True`) : pourquoi ça marche
- **Livrable : une texture tuilable prête pour un moteur de jeu**

## Module 4 — Construire sa série d'œuvres
- Choisir des seeds : curation et cohérence visuelle
- Hautes résolutions (2048 px) pour l'impression
- Numérotation et certificats (la seed = la signature)
- **Livrable : une série de 10 œuvres numérotées**

## Module 5 — Vendre
- Où vendre : impressions, textures de jeux, pochettes, licences
- Fixer ses prix ; ce qui se vend vraiment (données honnêtes)
- Présenter une galerie (GitHub Pages, galerie.html comme modèle)
- **Livrable : une page de vente en ligne**

## Module 6 — Aller plus loin
- Modifier la palette (créer son style)
- Coupler le modèle `FractalCode8Model` à l'art (art piloté par l'IA)
- Publier sa propre variante sur PyPI

## Bonus
- Fichiers de code de chaque module
- Accès à la galerie interactive
- Communauté (issues GitHub / Linktree)
