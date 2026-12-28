"""A few hundred random problems, compared with answers that do not come from PathTube. `random_problems.py` runs as many as you like."""
import pytest

from random_problems import KINDS, judge, solve

SEEDS = {"free_fermions": 6, "flipped_spins": 6, "clifford_circuits": 6, "derivatives": 10, "derivatives_on_chains": 6, "pulses": 10}


@pytest.mark.parametrize("kind", KINDS)
def test_against_the_reference(kind):
    rows = [row for seed in range(SEEDS.get(kind, 20)) for row in solve((kind, seed))]
    outside, wrong = judge(rows)
    assert not wrong
    assert len(outside) <= 0.02 * len(rows)                  # an estimate, not a bound
    assert all(abs(row["value"] - row["exact"]) < 1e-9 for row in rows if row["error"] == 0 and "allowed" not in row)
