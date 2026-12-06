<!-- SPDX-License-Identifier: CC-BY-NC-SA-4.0 -->

# Game design — NEON 8 Mobile (Bloxks)

Court. V1 = simple, on itère.

## Boucle de jeu

Swipe → esquive → survie → score. Une partie = 30 s à 2 min. One-more-try.

## Difficulté (copiée de game.html, déjà calibrée)

| Score (m) | Vitesse (px/s) | Espacement obstacles |
|---|---|---|
| 0 | 260 | 1,5 s |
| 150 | 350 | 1,3 s |
| 400 | 480 | 1,1 s |
| 700 | 560 | 1,0 s |
| 1000 | 640 | 0,9 s |

- Deux types d'obstacles seulement au début (pyramides roses, portiques verts).
- Au-delà de 300 m : mix aléatoire des deux, plus rapprochés.
- Test : un débutant doit mourir vers 50–100 m. Un bon joueur vers 400–600 m.

## Progression

- 5 mondes = 5 fonds Code 8. Monde suivant débloqué à 100 / 250 / 500 / 800 m.
- Le monde reste débloqué, sélectionnable à l'accueil.
- **Défi quotidien** : chaque jour, une graine du jour (ex. seed = jour de l'année) → même décor pour tous les joueurs + classement local du jour. Cohérent avec le positionnement Code 8 (graine = signature vérifiable).

## Monétisation

1. **Gratuit + pub récompensée** : « CONTINUER » après game over (1×par partie). Bloxks gère l'ads SDK.
2. **Skins 0,99 €** : nouveaux fonds/graines premium (« Pack Monde Néon 2 — graine signature vérifiable »).
3. Pas d'achat avant la v1 est jouable. D'abord les installs, ensuite la monétisation.

## Ce qui est déjà prêt

- Gameplay calibré : `game.html` (vitesse, espacement, collisions testés).
- Assets : `sales/bloxks-assets/` (10 fichiers, dimensions iPhone).
- Prompt Bloxks : `sales/bloxks-prompt.md`.

## Coûts réels

- Bloxks : $0 pour tester, $25/mois pour publier.
- Apple Developer : 99 €/an (obligatoire pour App Store). Google Play : 25 $ une fois.
- Budget v1 : ~150 € la première année.
