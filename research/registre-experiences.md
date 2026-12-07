# Registre expérimental Code 8

> Chaque expérience suit le format de la charte scientifique
> ([DOSSIER-SCIENTIFIQUE-V1.md](DOSSIER-SCIENTIFIQUE-V1.md), § 6) :
> hypothèse annoncée avant le test, méthode reproductible, métriques
> définies à l'avance, comparaison avec une référence, limites et
> échecs conservés.

Statuts : 🟢 consolidé (code + résultats dans le dépôt) · 🟡 partiel (résultats existants hors dépôt, à consolider) · 🔴 à faire.

Les expériences exécutables et leurs comptes rendus sont dans
[experiments/](experiments/).

## EXP-001 — Dynamique 8×8 : stabilité

| Champ | Contenu |
|---|---|
| Hypothèse | L'itération v ← tanh(φ·Av) reste bornée et présente des points fixes atteignables |
| Méthode | `code8/generator.py`, `tests/test_generator.py` |
| Métriques | Bornage des valeurs, convergence vers point fixe |
| Résultat | 🟢 Valeurs dans (−1, 1), convergence testée, antisymétrie de A vérifiée |
| Limites | Analyse complète des valeurs propres et du bassin d'attraction : 🔴 à faire |

## EXP-002 — Générateur de bits (RNG chaotique)

| Champ | Contenu |
|---|---|
| Hypothèse | Le flux de bits est déterministe par graine et reproductible |
| Méthode | `generate_random_bits`, `tests/test_generator.py` |
| Résultat | 🟢 Déterminisme, longueur et alphabet {0,1} testés |
| Limites | 🔴 **Audit de qualité statistique (batterie type NIST/PractRand) et de sécurité non mené.** Ce générateur n'est pas cryptographique et ne doit pas être présenté comme tel |

## EXP-003 — Modèle fractal (apprentissage)

| Champ | Contenu |
|---|---|
| Hypothèse | Le modèle 8 branches SU(3)-équivariant entraîne sans divergence |
| Méthode | `code8/model.py`, `tests/test_model.py` |
| Résultat | 🟢 Perte décroissante, déterminisme par graine |
| Limites | Comparaison avec une référence classique (MLP équivalent) : 🔴 à faire avant toute annonce de supériorité |

## EXP-004 — Détection d'anomalies (synthétique)

| Champ | Contenu |
|---|---|
| Hypothèse | La dynamique Code 8 sépare des anomalies injectées dans des séries synthétiques |
| Méthode | Pré-inscrite : [experiments/exp004-anomalies/PROTOCOL.md](experiments/exp004-anomalies/PROTOCOL.md) — code : `run.py`, graines 42/43 |
| Résultat | 🟢 **Exécutée** : AUC 0,8443 (Code 8) vs 0,7510 (référence brute). Signal positif vs référence (+9,3 pts) mais **seuil de succès annoncé (0,90) non atteint** — compte rendu : [RESULTS.md](experiments/exp004-anomalies/RESULTS.md) |
| Limites | Conditions favorables restreintes (spikes forts) ; transfert réel non prétendu (cf. EXP-006) |

## EXP-005 — MNIST (pilote)

| Champ | Contenu |
|---|---|
| Hypothèse | Les caractéristiques de la dynamique apportent de l'information discriminante au-delà de statistiques triviales à budget égal |
| Méthode | Pré-inscrite : [experiments/exp005-mnist/PROTOCOL.md](experiments/exp005-mnist/PROTOCOL.md) — pilote 2 000/1 000, graine 42 |
| Résultat | 🔴 **Négatif, conservé** : exactitude 0,5410 (Code 8) < 0,5860 (référence) ; contexte pixels bruts 0,8840. La dynamique comme extracteur de caractéristiques sur champs 8×8 compressés ne fonctionne pas — compte rendu : [RESULTS.md](experiments/exp005-mnist/RESULTS.md) |
| Décision | Voie « classification par extraction dynamique » abandonnée telle quelle ; priorité aux usages génératifs déjà démontrés. Cohérent avec EXP-006 (SKAB) |

## EXP-006 — SKAB (résultat défavorable — conservé)

| Champ | Contenu |
|---|---|
| Hypothèse | Transfert des résultats synthétiques au jeu réel SKAB |
| Résultat | 🔴 **Défavorable à Code 8** : les performances n'ont pas atteint celles des méthodes classiques |
| Décision | Résultat conservé intégralement (Règle 4 de la charte). Il délimite le domaine de validité : les résultats synthétiques positifs ne se transfèrent pas directement à ce jeu réel |
| Suite | Analyser les causes (volume de données, prétraitement, hyperparamètres) avant toute nouvelle tentative |

## EXP-007 — Preuves combinatoires

| Champ | Contenu |
|---|---|
| Hypothèse | Les fondements combinatoires annoncés sont prouvables mécaniquement |
| Méthode | `python -m code8.combinatorics`, `tests/test_combinatorics.py` |
| Résultat | 🟢 8 vérifications passent : 56 triplets, code [8,4,4] (16 mots, d_min 4), 14 blocs S(3,4,8), couverture exacte des 56 triplets, intersections 0/2, réplication 7 |
| Limites | Résultats classiques : l'originalité est l'architecture, pas les théorèmes |

## EXP-008 — E8 via Construction A

| Champ | Contenu |
|---|---|
| Hypothèse | Le code [8,4,4] donne le réseau E8 par Construction A (résultat classique), et cette propriété est vérifiable dans le dépôt |
| Méthode | `python -m code8.e8`, `tests/test_e8.py`, note : [../note-e8-construction-a.md](../note-e8-construction-a.md) |
| Résultat | 🟢 9 vérifications PASS : 240 racines, normes, angles 60/90/120°, 16 + 224 = 240 (les 14 blocs engendrent 224 racines), unimodularité |
| Limites | Résultat classique non re-découvert ; **aucune** conséquence physique ou cognitive n'en découle pour la branche Humain |

---

## Format imposé aux nouvelles expériences

1. Hypothèse formulée **avant** le test.
2. Jeu de données identifié et accessible.
3. Méthode reproductible (code + paramètres versionnés).
4. Métriques définies à l'avance.
5. Comparaison avec au moins une référence solide.
6. Limites et échecs documentés.
7. Entrée ajoutée à ce registre, quel que soit le résultat.
