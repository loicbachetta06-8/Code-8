# Checklist de publication PyPI — code8-fractal

## État actuel

- ✅ Package complet (`src/code8/`), 24 tests, build sdist + wheel validé
- ✅ Workflow de publication : `.github/workflows/publish.yml`
  (déclenché par une GitHub Release ; exécute les tests puis publie)
- ✅ Nom du package : `code8-fractal` (disponibilité à confirmer à la 1ʳᵉ release)

## Étapes (une fois)

1. **Fusionner la PR #1** → https://github.com/loicbachetta06-8/Code-8/pull/1
2. **Créer un compte PyPI** → https://pypi.org/register
3. **Créer un token d'API** → https://pypi.org/manage/account/token
   - "Add API token", scope : *Entire account* (à restreindre au projet
     après la première publication)
   - Le token commence par `pypi-...` — **ne jamais le committer**
4. **Ajouter le secret GitHub** →
   `Settings → Secrets and variables → Actions → New repository secret`
   - Name : `PYPI_API_TOKEN`
   - Secret : coller le token

## Publier une version

1. Vérifier que `version` dans `pyproject.toml` est à jour (PyPI n'accepte
   jamais deux fois le même numéro de version)
2. GitHub → `Releases → Draft a new release`
   - Tag : `v0.1.0` (doit correspondre à la version du package)
   - Titre + notes de version, puis **Publish release**
3. Onglet **Actions** : le workflow "Publish to PyPI" s'exécute
   (tests → build → upload), ~2 min
4. Vérifier sur https://pypi.org/project/code8-fractal/

Ensuite, n'importe qui peut installer :

```bash
pip install code8-fractal
```

## Si le nom est déjà pris

Si l'upload échoue avec une erreur du type "name already in use" :

1. Choisir un autre nom (ex. `code8-fractal-su3`)
2. Changer `name` dans `pyproject.toml` (et la référence dans le README)
3. Re-tagguer et republier la release

## Après la première publication

- Restreindre le token PyPI au projet (*scope: project*)
- Activer "Publishing" via OIDC (Trusted Publishing) si souhaité :
  https://docs.pypi.org/trusted-publishers/ — supprime le besoin de token
- À chaque évolution du code : bump de version → release → publication auto
