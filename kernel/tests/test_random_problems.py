"""A few hundred random problems, compared with answers that do not come from PathTube. `random_problems.py` runs as many as you like."""
import pytest

from random_problems import KINDS, judge, solve

SEEDS = {"free_fermions": 6, "flipped_spins": 6, "couplings_at_all_distances": 4, "clifford_circuits": 6,
         "derivatives": 10, "derivatives_on_chains": 6, "pulses": 10}


@pytest.mark.parametrize("kind", KINDS)
def test_against_the_reference(kind):
    rows = [row for seed in range(SEEDS.get(kind, 20)) for row in solve((kind, seed))]
    outside, wrong = judge(rows)
    assert not wrong
    assert len(outside) <= max(1, 0.02 * len(rows))          # an estimate, not a bound
    assert all(abs(row["value"] - row["exact"]) < 1e-9 for row in rows if row["error"] == 0 and "allowed" not in row)


@pytest.mark.parametrize("seed", [500016, 500963, 501528])
def test_a_chain_is_left_to_the_windows(seed):
    """On a chain the value settles quickly with the size of the windows. If the estimated error does not show this, the path tube takes over,
    which needs more time and here reports an error that is too small."""
    row, = solve(("free_fermions", seed))
    assert row["method"] == "LinkedClusterResult" and row["converged"] and abs(row["value"] - row["exact"]) < row["error"]
