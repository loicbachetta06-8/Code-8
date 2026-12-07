# research/ — Branches CODE 8 SCIENCES et CODE 8 HUMAIN

Ce dossier concentre les travaux de consolidation (Phase 1 de la stratégie).
L'œuvre éditoriale transmet les deux branches ; elle n'est pas une troisième
preuve scientifique.

## Documents

| Fichier | Rôle |
|---|---|
| [STRATEGIE.md](STRATEGIE.md) | Document directeur validé (double vocation, feuille de route 12 mois) |
| [DOSSIER-SCIENTIFIQUE-V1.md](DOSSIER-SCIENTIFIQUE-V1.md) | Dossier scientifique V1 : résultats démontrés, tableau de statut, charte |
| [registre-experiences.md](registre-experiences.md) | Registre expérimental (résultats positifs **et** défavorables) |
| [referentiel-humain-v1.md](referentiel-humain-v1.md) | Référentiel humain V1 : 8 dimensions, 56 facultés, bilan exploratoire |

## Preuve exécutable des fondements combinatoires

```bash
pip install -e .[dev]
python -m code8.combinatorics   # 8 vérifications : 56 triplets, [8,4,4], S(3,4,8)
pytest tests/test_combinatorics.py
```

Les deux branches ne se servent jamais mutuellement de preuve : les résultats
mathématiques (branche Sciences) sont des faits combinatoires classiques ;
les 8 dimensions et 56 facultés (branche Humain) sont des hypothèses de
design, jamais présentées comme découvertes.
