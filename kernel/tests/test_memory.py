"""The memory limit: its default, how it is written, and what a warning says about it."""
import warnings

import pytest

import pathtube as pt
from pathtube import memory
from pathtube.expectation import what_may_help
from pathtube.result import WindowedPathTubeResult


def test_the_memory_of_this_machine_is_known():
    assert 2 ** 28 < memory.memory_of_the_machine() < 2 ** 50


@pytest.mark.parametrize("installed, default", [(2e9, 1e9), (6e9, 3e9), (8e9, 4e9), (64e9, 4e9), (float("inf"), 4e9)])
def test_the_default_leaves_half_of_a_small_machine_free(monkeypatch, installed, default):
    monkeypatch.setattr(memory, "memory_of_the_machine", lambda: installed)
    assert memory.parse_memory(None) == default and memory.parse_memory("24GB") == 24e9 and memory.parse_memory(5e6) == 5e6
    with pytest.raises(ValueError, match="24GB"):
        memory.parse_memory("much")


@pytest.mark.parametrize("membership, file, expected", [
    ("0::/\n", "memory.max", 3e9), ("0::/job/step\n", "job/memory.max", 3e9), ("0::/elsewhere\n", "memory.max", 3e9),
    ("9:cpu:/x\n5:memory:/job/step\n", "memory/job/memory.limit_in_bytes", 3e9), ("0::/\n", "nothing", float("inf"))])
def test_the_limit_of_a_container_or_batch_job_counts(tmp_path, membership, file, expected):
    (tmp_path / file).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / file).write_text("3000000000\n")
    (tmp_path / "job").mkdir(exist_ok=True)
    (tmp_path / "job" / "memory.high").write_text("max\n")
    (tmp_path / "membership").write_text(membership)
    assert memory.limit_of_the_job(tmp_path / "membership", tmp_path) == expected


def test_no_limit_of_a_job():
    assert memory.limit_of_the_job("/no/such/file", "/no/such/folder") == float("inf")


def late(**options):
    """The text of the warning for a magnet long after a sudden change, computed with little memory."""
    qubits = pt.Qubits(pt.SquareLattice(5, 5))
    hamiltonian = -sum(qubits.pauli_z[i] * qubits.pauli_z[j] for i, j in qubits.lattice.bonds) - 2 * sum(qubits.pauli_x)
    problem = pt.expectation(qubits.pauli_z[2, 2], qubits.all_zeros(), pt.time_evolution(hamiltonian, 1.0, time_step=0.1))
    with pytest.warns(UserWarning, match="not reached") as record:
        problem.compute(target_error=1e-4, **options)
    return str(record[-1].message)


def test_a_warning_says_what_may_help(monkeypatch):
    monkeypatch.setattr(memory, "memory_of_the_machine", lambda: 64e9)
    assert late(method="path_tube", memory_limit="20MB").endswith('A larger memory_limit, for example "80MB", may help.')
    assert late(method="linked_clusters", largest_window=9).endswith('example "16GB", and a larger largest_window may help.')
    assert "memory_limit" not in late(max_configurations=64)                                    # the size was chosen
    large_window = object.__new__(WindowedPathTubeResult)
    vars(large_window).update(time_step_error=0.001, truncation_error=0.01, window_error=0.01, max_configurations=65536)
    assert what_may_help(large_window, 16e9).endswith('. method="windowed_path_tube" with max_configurations=262144 may help.')
    monkeypatch.setattr(memory, "memory_of_the_machine", lambda: 30e6)                          # nothing more to give
    assert "memory_limit" not in late(method="path_tube", memory_limit="20MB")


def test_nothing_is_said_if_the_time_step_is_to_blame():
    qubits = pt.Qubits(8)
    hamiltonian = sum(qubits.pauli_x[i] * qubits.pauli_x[i + 1] for i in range(7)) + sum(qubits.pauli_z)
    problem = pt.expectation(qubits.pauli_z[3], qubits.all_zeros(), pt.time_evolution(hamiltonian, 2.0, time_step=0.5))
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = problem.compute(target_error=1e-6)
    assert not result.converged and result.time_step_error > 0 and not any("memory_limit" in str(entry.message) for entry in record)
