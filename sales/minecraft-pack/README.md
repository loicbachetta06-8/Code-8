<!-- SPDX-License-Identifier: CC-BY-NC-SA-4.0 -->

# Pack Minecraft Code 8

Textures de blocs 16×16 **réellement générées** par le moteur Code 8 (`--tileable`).
Minecraft Java 1.21+ (pack_format 34).

| Bloc | Graine |
|---|---|
| stone | 11 |
| dirt | 23 |
| sand | 37 |
| oak_planks | 59 |
| bricks | 89 |
| obsidian | 144 |

## Installation (joueurs)

1. Copier le dossier `Code8/` dans `.minecraft/resourcepacks/`
2. Minecraft → Options → Packs de ressources → activer « Code8 »

## Zip prêt

`dist/code8-minecraft-textures-v1.zip` — structure correcte (pack.mcmeta à la racine du pack).

## Vendre

- **Gratuit** sur Planet Minecraft / CurseForge → acquisition (comme la galerie)
- **Version étendue 64×64, 20+ blocs** → 4,99 € sur itch.io
- Chaque texture = graine vérifiable (`code8 verify --seed 11 --image stone.png`)

## Régénérer / étendre

```bash
PYTHONPATH=src python3 -m code8.cli art --size 16 --tileable --seed 11 --out stone.png
```
