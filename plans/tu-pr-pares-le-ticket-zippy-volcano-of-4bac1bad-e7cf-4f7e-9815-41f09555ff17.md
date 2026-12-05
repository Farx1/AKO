## Contexte
check(gate_runs<1) ne lance aucun cas et renvoie oracle_overflow. Même défaut que bench_op (#60).

## Plan
1. ako/search/correctness.py, check(), après `runs = gate_runs`: `if runs < 1: raise ValueError(f"gate_runs must be >= 1, got {runs}")`.
2. tests/test_search_correctness.py: ajouter `import pytest` et un test paramétré gate_runs in (0, -1) avec `pytest.raises(ValueError)`.
3. Lancer `bash ~/.claude/scripts/run_tests.sh tests/test_search_correctness.py`, puis la suite complète.

## Vérification
Défauts (gate_runs=None, stochastic=True gate_runs=2) inchangés. Seul appelant hors tests: ako/search/measure.py:54, sans gate_runs.
