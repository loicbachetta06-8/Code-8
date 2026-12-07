# Note E8 — le réseau E8 via la Construction A sur le code de Hamming étendu [8,4,4]

> CODE 8 SCIENCES · Axe A · Annexe du [dossier scientifique V1](DOSSIER-SCIENTIFIQUE-V1.md)
> Version 1.0 · 7 décembre 2026

## 1. Objet et honnêteté préalable

Le corpus Code 8 mentionne un « lien avec le réseau E8 ». Cette note établit
**exactement** ce qui est vrai, classique, et vérifiable — et ce qui ne
l'est pas.

**Avertissement** : la construction décrite ci-dessous est un résultat
**classique et publié** (Conway & Sloane, *Sphere Packings, Lattices and
Groups*, ch. 5–7). L'apport du présent document n'est pas la découverte de
ce lien, mais sa **vérification exécutable** dans le dépôt, de sorte que
l'architecture Code 8 repose sur des objets dont les propriétés sont
rejouables par quiconque.

## 2. La construction

Soit C le code de Hamming étendu [8,4,4] (16 mots, cf.
`code8.combinatorics`). La **Construction A** associe à C le réseau

    A(C) = { (1/√2) · x  :  x ∈ Z^8,  x mod 2 ∈ C }

où « x mod 2 » est le vecteur des parités (−1 comptant comme 1).

**Théorème classique** : A([8,4,4]) est isométrique au réseau racine **E8**.

## 3. Vérification exécutable

```bash
python -m code8.e8          # 9 vérifications
pytest tests/test_e8.py
```

Source : `src/code8/e8.py`. Les neuf vérifications, toutes PASS :

| # | Propriété vérifiée | Détail |
|---|---|---|
| V1 | **240 vecteurs minimaux distincts** (les racines) | 240 |
| V2 | Norme minimale 2 (après mise à l'échelle 1/√2) | normes toutes égales |
| V3 | Stabilité par opposé | oui |
| V4 | Appartenance au réseau (parité dans C) | oui, racine par racine |
| V5 | Produits scalaires entiers et bornés | {−4, −2, 2, 4} non mis à l'échelle |
| V6 | Angles 60° / 90° / 120° hors paires colinéaires | cosinus ±1/2 |
| V7 | Paires colinéaires = racine contre son opposé | produit −4 |
| V8 | Décomposition des racines : **16** de type (±2)e_i + **224** de type (±1)^4 | 14 mots de poids 4 × 2⁴ signes = 224 |
| V9 | **Unimodularité** : det(A(C)) mis à l'échelle = 1 | indice 16 dans Z⁸, divisé par (√2)⁸ = 16 |

La chaîne V8 → V1 mérite d'être lue lentement : les **14 mots de poids 4**
du code — précisément les 14 blocs du système de Steiner S(3,4,8) démontrés
dans `code8.combinatorics` — engendrent, avec leurs 2⁴ choix de signes,
224 des 240 racines de E8. Les 16 restantes sont les demi-droites ±2e_i.

## 4. Ce qui est établi — et ce qui ne l'est pas

| Affirmation | Statut |
|---|---|
| Le code [8,4,4] donne E8 par Construction A | ✅ Établi (classique) et **vérifié par code** dans ce dépôt |
| Les 14 blocs de Steiner structurent 224 des 240 racines | ✅ Établi et vérifié (V8) |
| Le réseau E8 est unimodulaire pair de rang 8, unique | ✅ Classique (contexte, non re-démontré ici) |
| « L'architecture Code 8 est fondée sur E8 » | ⚠️ Formulation excessive. Ce qui est vrai : le **même objet combinatoire** (le code [8,4,4]) sous-tend à la fois la structure de blocs du corpus et le réseau E8 via Construction A |
| Propriétés physiques ou cognitives de E8 transférées au modèle humain | ❌ **Non établi** — aucune conséquence de cette note ne vaut pour la branche CODE 8 HUMAIN |

## 5. Portée pour le corpus Code 8

Ce que cette note autorise à dire, dans les ouvrages comme dans la
communication :

> *« L'ossature combinatoire du Code 8 — 8 éléments, 56 triplets, 14 blocs —
> est celle du code de Hamming étendu [8,4,4], qui est aussi, via la
> Construction A de Conway et Sloane, le squelette du réseau E8 : ses 14
> blocs engendrent 224 des 240 racines. Cette propriété, classique, est
> vérifiée exécutablement dans le dépôt du projet. »*

Ce qu'elle n'autorise pas : toute affirmation du type « Code 8 est le réseau
E8 », « les facultés humaines suivent la symétrie de E8 », ou tout transfert
de prestige physique vers le modèle humain. Les niveaux de preuve restent
séparés (charte, règle 2).

## 6. Références

- J. H. Conway, N. J. A. Sloane, *Sphere Packings, Lattices and Groups*,
  3ᵉ éd., Springer, 1999 — Construction A (ch. 5), E8 (ch. 4, 8).
- F. J. MacWilliams, N. J. A. Sloane, *The Theory of Error-Correcting
  Codes*, North-Holland, 1977 — code de Hamming étendu et S(3,4,8).
