# Chapitre 3 — Maîtriser les paramètres : le studio de contrôle

> Objectif : passer de « l'algorithme fait ce qu'il veut » à « je sais
> obtenir le rendu que je veux ».

## 3.1 La profondeur : le curseur du chaos

| depth | Rendu | Usage |
|-------|-------|-------|
| 1–2 | ondes douces, quasi sinusoïdales | fonds calmes, dégradés |
| 4–8 | volutes et replis nets | œuvres « classiques » |
| 10–14 | structures denses, entrelacs | textures riches |
| 16+ | quasi-bruit organisé | effets, sci-fi |

Le chaos n'efface pas la structure de fond : à graine égale, la même
« géographie » se plie de plus en plus finement (chapitre 1, expérience 1.4).

## 3.2 Le domaine : zoomer dans la structure

Le champ initial échantillonne les coordonnées dans [−2, 2]. Ce choix est
arbitraire : c'est une **fenêtre** sur les ondes. En changer, c'est zoomer :

```python
# dans code8/art.py, fonction _initial_field :
xs = np.linspace(-2.0, 2.0, size)   # → np.linspace(-0.5, 0.5, size) : gros plan
                                    # → np.linspace(-6.0, 6.0, size) : vue large
```

Petite fenêtre = grandes formes lisses ; grande fenêtre = mouvement fin et
dense. C'est l'équivalent du choix de focale en photographie.

## 3.3 Les textures sans couture : la physique du raccord

Une texture « tuilable » doit vérifier : l'image continue exactement au
bord (la colonne 512 doit être suivie naturellement par la colonne 1).
Deux conditions suffisent ici :

1. **Champ initial périodique** : on échantillonne [0, 2π) avec des
   fréquences entières → `sin(k·(x + 2π)) = sin(k·x)` exactement
2. **Dynamique par pixel** : chaque pixel évolue seul, sans couplage
   spatial → la périodicité est conservée par toutes les itérations

```python
from code8 import generate_art
generate_art("tile.png", size=512, seed=42, tileable=True)
```

Résultat : la texture se répète à l'infini sans aucune couture, vérifié
par un test automatisé du package.

## 3.4 Haute résolution : recalculée, pas agrandie

Une image 2048 px n'est pas un agrandissement de la 512 : elle est
**recalculée** avec 4× plus d'échantillons des mêmes ondes. La structure
est identique, les détails plus fins. Implication pratique : explorez en
512 (rapide), ne générez le 2048 que pour les images finales retenues.

## 3.5 Le trio gagnant : recette de production

1. Explorez : 20 graines, depth 8, 512 px → gardez 3–5 graines
2. Réglez : pour chaque graine retenue, testez depth 6 / 10 / 14
3. Produisez : taille finale 1024–2048 px, PNG

## 3.6 Exercice

Trouvez un couple (graine, depth) qui ressemble à : (a) du marbre,
(b) du corail, (c) une nébuleuse. Notez vos couples — ce sont vos
« presets » personnels, réutilisables au chapitre 4.

*Chapitre 3 — © 2026 Loïc Bachetta, CC BY-NC-SA 4.0.*
