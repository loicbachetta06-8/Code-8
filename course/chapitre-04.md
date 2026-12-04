# Chapitre 4 — Construire sa série : de l'image à l'œuvre

> Objectif : produire une **collection cohérente et numérotée** — le
> format que les acheteurs reconnaissent.

## 4.1 Une image n'est pas une œuvre

Une belle image isolée se vend mal. Une **série** — 8 à 12 pièces avec une
identité commune, une numérotation, un titre — se vend. La bonne nouvelle :
l'algorithme garantit la cohérence (même moteur), il ne reste que deux
choix à verrouiller.

## 4.2 Verrouiller le style

Choisissez UNE combinaison et ne la changez plus sur toute la série :

- même **profondeur** (ex. 10)
- même **taille** de rendu (ex. 2048 px)
- même **domaine** (fenêtre de coordonnées, chap. 3.2) si vous le modifiez

Seule la **graine** varie d'une pièce à l'autre. C'est votre variable
artistique — tout le reste est le « style » de la série.

## 4.3 La curation : 1 retenue pour 10 générées

Générez large, gardez peu :

```python
from code8 import generate_art

for seed in range(100, 140):
    generate_art(f"essais/e-{seed}.png", size=512, depth=10, seed=seed)
```

Regardez la planche (ouvertes en grille dans votre visionneuse) et ne
gardez que celles qui vous arrêtent. 10 % de taux de sélection, c'est
normal — et c'est ce qui rend une série bonne.

## 4.4 Numérotation et certificats

Chaque pièce de la série porte :

- un **titre** (le vôtre) : « Marée II », « Entropie #7 »...
- sa **graine** : la signature vérifiable
- son rang : *édition 1/1* ou *3/10* (si vous vendez des copies)

Certificat minimal (fichier texte joint à la vente) :

```
Œuvre : Entropie #7
Artiste : <votre nom>
Algorithme : Code 8 (code8-fractal v0.1.0)
Graine : 142 — Profondeur : 10 — Résolution : 2048×2048
Commande de vérification :
  code8 art --size 2048 --seed 142 --depth 10 --out verif.png
```

Quiconque possède l'outil peut régénérer l'œuvre pixel par pixel : c'est
la preuve d'authenticité, gratuite et inviolable.

## 4.5 Produire la série finale

```python
from code8 import generate_art

SERIE = [142, 187, 203, 219, 244, 251, 288, 302]
for rang, seed in enumerate(SERIE, 1):
    generate_art(f"serie/entropie-{rang:02d}-seed{seed}.png",
                 size=2048, depth=10, seed=seed)
```

Huit œuvres 2048 px en moins d'une minute. Votre travail : les titres.

## 4.6 Exercice (le vrai)

Créez une série de 8 pièces : thème choisi, style verrouillé, titres
rédigés, certificats prêts. C'est le livrable de ce chapitre — et le
stock du chapitre 5 (la vente).

*Chapitre 4 — © 2026 Loïc Bachetta, CC BY-NC-SA 4.0.*
