# Code 8 — Dossier scientifique V1

> Document de référence de la branche **CODE 8 SCIENCES**.
> Version 1.0 · 7 décembre 2026 · Statut : consolidation (Phase 1)
> Branche humaine : voir [referentiel-humain-v1.md](referentiel-humain-v1.md).
> Les deux branches partagent une architecture mais **ne se servent jamais mutuellement de preuve**.

## 1. Objet

Ce dossier expose ce qui est **mathématiquement défini et démontrable** dans
l'architecture Code 8, indépendamment de toute interprétation humaine, et
distingue explicitement ces résultats des hypothèses de conception.

Question directrice : *existe-t-il des propriétés mathématiques et
informatiques intéressantes dans l'architecture Code 8, et peut-on les
démontrer indépendamment de son interprétation humaine ?*

## 2. Résultats démontrés et vérifiables par code

Tout ce qui suit est prouvé mécaniquement par `python -m code8.combinatorics`
(source : `src/code8/combinatorics.py`, tests : `tests/test_combinatorics.py`).

| # | Énoncé | Détail |
|---|--------|--------|
| R1 | **56 triplets** sur 8 éléments | C(8,3) = 8·7·6/3! = 56 |
| R2 | **Code de Hamming étendu [8,4,4]** | 16 mots de code, distribution des poids {0: 1, 4: 14, 8: 1}, distance minimale 4 |
| R3 | **Système de Steiner S(3,4,8)** | Les 14 mots de poids 4 forment les blocs : chaque 3-sous-ensemble appartient à exactement un bloc |
| R4 | **Propriétés de S(3,4,8)** | 14 blocs de taille 4 ; chaque point appartient à exactement 7 blocs ; deux blocs quelconques se coupent en 0 ou 2 points |

Ces quatre résultats sont des faits combinatoires classiques ; l'originalité
du travail Code 8 ne réside pas dans leur énoncé mais dans **l'architecture**
qui les relie (dynamique 8×8, réseau de fréquences, constante φ) et dans les
applications génératives. Le dossier doit le dire explicitement : revendiquer
comme « découverte » un théorème connu détruirait la crédibilité du projet.

### Preuve exécutable

```bash
pip install -e .[dev]
python -m code8.combinatorics   # rapport complet, 8 vérifications
pytest tests/test_combinatorics.py
```

La preuve est un programme reproductible, pas une affirmation de texte :
toute personne peut la rejouer en quelques secondes.

## 3. Tableau de statut des affirmations du corpus

| Élément | Statut | Justification |
|---|---|---|
| 56 triplets sur 8 éléments | ✅ **Démontré** | R1, vérifié par code |
| 14 blocs de Steiner | ✅ **Démontré** | R3–R4, vérifié par code |
| Correspondance Hamming [8,4,4] ↔ Steiner S(3,4,8) | ✅ **Démontré** | Résultat classique, rejoué par code |
| Lien avec le réseau E8 | ⚠️ **Partiel / à documenter** | Lien réel via la Construction A (le code [8,4,4] engendre un sous-réseau de E8) — référence bibliographique à rédiger, **pas** une correspondance complète démontrée par nos soins |
| Dynamique 8×8 (constantes SU(3), φ, tanh) | ✅ **Implémentée et testée** | `code8/generator.py` : antisymétrie de A, bornage tanh, déterminisme par graine |
| 8 dimensions du fonctionnement humain | 🔶 **Hypothèse de conception** | Voir branche CODE 8 HUMAIN — nomenclature de travail, non validée |
| 56 facultés psychologiques | 🔶 **Hypothèse de conception** | La bijection « triplets ↔ facultés » est un **choix de design**, pas un résultat mathématique ni une découverte empirique |
| Modèle neuroscientifique de la conscience | ❌ **Non démontré** | Aucune preuve expérimentale ; ne jamais présenter ce modèle comme validé |

## 4. Fondements dynamiques (implémentés)

Définitions portées par le code :

- **Espace** : ℝ⁸ muni de la matrice d'interaction antisymétrique
  A_ij = Σ_m f_mij (constantes de structure de SU(3), cf. `generator.py`).
- **Dynamique** : v ← tanh(φ · A v), itérée ; conservée dans
  `step()` et testée (`tests/test_generator.py`).
- **Extracteur** : lecture de bits déterministe par graine
  (`generate_random_bits`), reproductible et testée.
- **Modèle neuronal** : 8 branches de couches SU(3)-équivariantes,
  mélange pondéré par 1/φ (`code8/model.py`).

Limites assumées : la couche équivariante est une construction inspirée de
SU(3), pas une démonstration d'équivariance formelle complète ; le
générateur de bits est un PRNG chaotique, **pas** un RNG cryptographique
(audit à mener, cf. registre des expériences).

## 5. Objets à formaliser (travail restant, Axe A)

| Objet | Travail à réaliser |
|---|---|
| Espace à 8 dimensions | Définir précisément coordonnées, métrique et interprétation de chaque axe |
| « Trois triplets » | Définir leur rôle exact dans l'architecture (choix des 3 coordonnées par branche dans `model._split`) |
| Centre H | Formaliser son statut : constante mathématique, élément structurel, ou pur symbole éditorial |
| π et φ | φ intervient dans la dynamique (poids de mélange, pas de temps) ; π n'est **pas** une dimension — ne jamais les confondre avec les 8 axes |
| Lien E8 | ✅ Fait : [note-e8-construction-a.md](note-e8-construction-a.md) — Construction A vérifiée exécutablement (`python -m code8.e8`) ; reste à définir ce que l'architecture en dit **et ne dit pas** |

## 6. Règles de qualité scientifique (charte, non négociable)

1. Pas de confusion corrélation / causalité.
2. Pas de validation circulaire : on ne démontre pas Code 8 avec des critères créés par Code 8.
3. Toute supériorité annoncée exige une comparaison équitable avec une référence solide.
4. Les résultats négatifs sont conservés (cf. SKAB dans le registre).
5. Protocoles et métriques définis **avant** l'observation (préinscription).
6. Protection des participants : information, consentement, minimisation des données.

## 7. Prochaines étapes (Phase 1 → 2)

- [x] Preuve exécutable des fondements combinatoires (ce dépôt)
- [x] Tableau de statut honnête (ce document)
- [x] Note E8 / Construction A — [note-e8-construction-a.md](note-e8-construction-a.md), 9 vérifications PASS (`python -m code8.e8`)
- [x] Registre expérimental consolidé — [registre-experiences.md](registre-experiences.md) + [experiments/](experiments/)
- [x] Reproduction de deux expériences avec code et paramètres : EXP-004 (anomalies synthétiques : signal positif vs référence, seuil annoncé non atteint) et EXP-005 (MNIST pilote : résultat négatif, conservé)
- [ ] Note mathématique soumise à relecture externe (mathématicien, puis informaticien/IA)

## 8. Protection et traçabilité

Chaque avancée est datée par l'historique Git de ce dépôt. Les versions
figées du dossier seront déposées sur Zenodo (DOI existant : 10.5281/zenodo.19569944)
pour horodatage pérenne. Les résultats défavorables font partie du patrimoine
et ne sont jamais supprimés.
