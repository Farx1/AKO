## Context
Clone propre sans GPU: README sans uv ni commande torch CPU, setup.sh sans `--python`, "176 tests" obsolète.

## Changements
1. `scripts/setup.sh`
   - `"$UV" venv .venv --clear --python 3.11`
   - avant `pip install -e`: `"$UV" pip install torch --index-url "${AKO_TORCH_INDEX:-https://download.pytorch.org/whl/cpu}"` (même URL que `.github/workflows/ci.yml:28`; GPU: `AKO_TORCH_INDEX=https://pypi.org/simple`)
2. `README.md` (l.242-253)
   - prérequis: uv (`curl -LsSf https://astral.sh/uv/install.sh | sh`, installé dans `~/.local/bin`), Python 3.11+
   - note: setup.sh installe torch CPU; variable `AKO_TORCH_INDEX` pour CUDA
   - `pytest -q` sans nombre de tests; idem pour `-m gpu` (supprimer "25 tests")
3. Aucun changement à `pyproject.toml`, CI ni dépendances.

## Vérification
- `pytest -q --collect-only | tail -1` (confirmer la suite)
- `bash scripts/setup.sh` dans un clone neuf sans GPU, puis `pytest -q`: code de sortie 0
- `grep -n "uv\|3.11\|whl/cpu" README.md scripts/setup.sh`
