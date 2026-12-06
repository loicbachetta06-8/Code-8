<!-- SPDX-License-Identifier: CC-BY-NC-SA-4.0 -->

# Pack assets Bloxks — NEON 8 Mobile

Tout est généré par le moteur Code 8. Dimensions pensées pour iPhone (1170×2532) — Bloxks redimensionne automatiquement pour Android.

| Fichier | Taille | Où l'utiliser dans Bloxks |
|---|---|---|
| `icon-1024x1024-seed88.png` | 1024×1024 | Icône de l'app (App Store / Play Store) |
| `splash-1170x2532.png` | 1170×2532 | Écran d'accueil / splash |
| `bg-portrait-seed12-1170x2532.png` | 1170×2532 | Fond monde 1 |
| `bg-portrait-seed34-1170x2532.png` | 1170×2532 | Fond monde 2 |
| `bg-portrait-seed55-1170x2532.png` | 1170×2532 | Fond monde 3 |
| `bg-portrait-seed77-1170x2532.png` | 1170×2532 | Fond monde 4 |
| `bg-portrait-seed91-1170x2532.png` | 1170×2532 | Fond monde 5 |
| `tile-01-seed11.png` | 512×512 | Texture de sol (tileable) |
| `tile-02-seed23.png` | 512×512 | Texture de sol alternative |
| `tile-03-seed37.png` | 512×512 | Texture de sol alternative |

## Pourquoi ces fichiers

- Les 5 fonds portrait = 5 "mondes" → sert la progression (1 monde par tranche de score).
- L'icône seed 88 est la **signature** : vérifiable avec `code8 verify --seed 88`.
- Les tuiles sont tileable (bordures raccordées par le moteur).

## Idée promo

Chaque mise à jour du jeu = une nouvelle graine = nouveau fond. Les joueurs voient que chaque monde est **unique et vérifiable**. C'est l'argument de vente Code 8.

## ZIP prêt

`dist/code8-bloxks-assets-v1.zip` (régénérable avec ce dossier).
