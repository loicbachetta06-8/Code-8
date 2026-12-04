# Seamless Texture Pack — Code 8 Fractals Vol. 1

6 textures **parfaitement sans couture** (512×512 px, PNG), générées par
l'algorithme Code 8. Vendable sur Unity Asset Store, Fab (Unreal),
itch.io, OpenGameArt (version gratuite).

## Fichiers

| Fichier | Seed | Profondeur | Ambiance |
|---|---|---|---|
| `tile-01-seed11.png`  | 11   | 6  | ondes douces |
| `tile-02-seed23.png`  | 23   | 8  | volutes moyennes |
| `tile-03-seed37.png`  | 37   | 10 | fractal dense |
| `tile-04-seed59.png`  | 59   | 12 | chaos riche |
| `tile-05-seed89.png`  | 89   | 6  | fluides calmes |
| `tile-06-seed144.png` | 144  | 9  | entrelacs |

## Pourquoi elles sont vraiment sans couture

La dynamique évolue chaque pixel indépendamment (aucun couplage spatial).
Le champ initial est périodique (fréquences entières sur [0, 2π)), donc
l'image se répète exactement : le bord droit continue le bord gauche,
le bas continue le haut. Vérifié par test automatisé
(`tests/test_art.py::test_tileable_periodic_field`).

## Régénérer / étendre le pack

```bash
code8 art --tileable --size 512 --depth 10 --seed <n> --out ma-texture.png
```

ou en Python :

```python
from code8 import generate_art
generate_art("texture.png", size=512, depth=10, seed=42, tileable=True)
```

## Licence et vente

- Images : © 2026 Loïc Bachetta — CC BY-NC-SA 4.0 en accès public ;
  licence commerciale requise pour intégration dans un produit vendu
  (contact : loicbachetta06@gmail.com)
- Suggestion de prix : 9,99 € le pack de 6 (asset store), ou vendues
  à l'unité 2,99 €
- Fiche produit : mettre en avant "procedural, seamless, seed-reproducible,
  includes generation tool"
