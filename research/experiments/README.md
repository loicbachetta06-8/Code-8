# Expériences — protocoles pré-inscrits, scripts et comptes rendus

Chaque dossier suit la charte du [dossier scientifique](../DOSSIER-SCIENTIFIQUE-V1.md) § 6 :
hypothèse annoncée avant le test, métriques définies à l'avance, comparaison
équitable, résultats négatifs conservés.

| Dossier | Expérience | Statut |
|---|---|---|
| [exp004-anomalies/](exp004-anomalies/) | Anomalies synthétiques (Code 8 vs référence à budget égal) | 🟢 Exécutée : signal positif vs référence, seuil annoncé non atteint |
| [exp005-mnist/](exp005-mnist/) | MNIST pilote (2 000/1 000, graine 42) | 🔴 Négatif, conservé |

Reproduction :

```bash
pip install -e .
python research/experiments/exp004-anomalies/run.py
python research/experiments/exp005-mnist/run.py /chemin/vers/mnist.npz
```
