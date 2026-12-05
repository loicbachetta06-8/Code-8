# Code 8 — Catalogue produits (offre commerciale)

Tout est généré depuis un seul moteur : la structure fractale Code 8
(8 dimensions, réseau de fréquences 8×8, nombre d'or, symétrie SU(3)).
Chaque produit est **reproductible par graine** — signature vérifiable.

## Positionnement — l'argument central (et ce qu'il ne faut pas dire)

L'argument de vente tient en une phrase :

> Des visuels originaux, générés par un moteur mathématique unique,
> reproductibles et vérifiables par graine — chaque œuvre est signée.

Les trois piliers, tous prouvables :

1. **Style original** : la combinaison constante d'évolution SU(3) +
   réseau 8×8 + nombre d'or ne ressemble ni au bruit procédural standard
   (Perlin/simplex) ni aux sorties d'IA générative.
2. **Signature vérifiable** : même graine → même image, démontré à
   l'identique entre deux implémentations indépendantes (Python
   `code8-fractal` et JavaScript du navigateur). Provenance prouvable,
   à vie.
3. **Un moteur, une famille** : art, terrains, parallaxe, textures et
   jeu sortent de la même structure — cohérence esthétique que des
   assets hétérogènes n'ont pas.

**À ne jamais écrire** dans un argumentaire : « personne ne peut générer
ces visuels », « technologie exclusive/inviolable », « impossible à
copier ». Le code est public (CC BY-NC-SA) : techniquement, quiconque le
clone obtient les mêmes images, et des IA génératives produisent du
synthwave similaire. La protection est **légale** (double licence) et
**par la marque + le corpus** (nom, histoire SU(3), cours, galerie), pas
technique. Tout texte qui prétend le contraire nous expose à être
contredit publiquement.

| # | Produit | Où le vendre | Prix indicatif | État |
|---|---------|--------------|----------------|------|
| 1 | **Pack Terrains** — heightmaps 16 bits tuilables + aperçus | itch.io, Fab, Asset Store | 7,99 € | ✅ prêt (`assets/`) |
| 2 | **Pack Fonds 2D** — parallaxe synthwave, scrolling infini | itch.io | 9,99 € | ✅ prêt (`assets/`) |
| 3 | **Pack Textures** — 6 textures sans couture 512 px | itch.io, OpenGameArt (gratuit) | 9,99 € | ✅ prêt (`textures/`) |
| 4 | **Pack Tout-en-un + outil** — assets + licence commerciale du générateur | itch.io | 24,99 € | ✅ prêt |
| 5 | **Licences commerciales `code8-fractal`** — bibliothèque pour entreprises | contact direct / GitHub Sponsors | 200–5 000 € | ✅ prêt (`LICENSE-COMMERCIAL.md`) |
| 6 | **Formation** — « Créer de l'art fractal avec les symétries SU(3) » | Gumroad, Udemy | 29–49 € | ✅ 6 chapitres rédigés (`course/`) ; reste mise en page/vidéo |
| 7 | **Galerie web** — vitrine gratuite qui vend le reste | GitHub Pages (déjà déployée à la fusion) | gratuit (acquisition) | ✅ prête (`gallery.html`) |
| 8 | **Jeu vitrine NEON 8** — runner synthwave jouable au navigateur, mondes générés par graine ; montre les packs en action | GitHub Pages, itch.io (HTML5) | gratuit (acquisition) | ✅ prêt (`game.html`) |

## Ordre de mise en vente recommandé

1. **Fusionner la PR #1** → galerie en ligne + dépôt vitrine propre
2. **itch.io** : publier le Pack Tout-en-un (produit 4) — le plus simple,
   tout est prêt (`sales/itch-io-page.md`)
3. **PyPI** : token + Release → `pip install code8-fractal` (crédibilité,
   `PUBLISHING.md`)
4. **Formation** : finaliser les modules 2–6 à partir du plan (revenu
   le plus stable à terme)
5. Décliner : Vol. 2 des packs = changer les graines (zéro travail)

## Visuels de vente

- `sales/showcase.png` — grille 3×2 des 6 familles d'assets (1536×1024)
- `sales/cover-630x500.png` — cover itch.io prête à l'emploi
- `assets/` et `textures/` — tous les fichiers produits

## Contact commercial

loicbachetta06@gmail.com — © 2026 Loïc Bachetta
Code public : CC BY-NC-SA 4.0 ; licences commerciales sur demande.
