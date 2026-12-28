"""The compiled kernel against the NumPy kernel, and against itself with another number of threads."""
import numpy as np
import pytest

from pathtube import simulation, sparse_state
from pathtube.sparse_state import Layout, SparseState


def random_state(generator, bits, size):
    configurations = np.unique(generator.integers(0, 2 ** bits, size))
    return SparseState(configurations, generator.normal(size=configurations.size) + 1j * generator.normal(size=configurations.size))


def random_unitary(generator, dimension):
    return np.linalg.qr(generator.normal(size=(dimension, dimension)) + 1j * generator.normal(size=(dimension, dimension)))[0]


@pytest.mark.parametrize("groups", [(0, 1), (2, 5), (4, 1), (3,)])
@pytest.mark.parametrize("size", [50, 30000])
def test_compiled_kernel_agrees_with_numpy(groups, size, monkeypatch):
    generator = np.random.default_rng(1)
    layout = Layout([(0, 1), (2,), (3, 4, 5), (6, 7), (8, 9), (10, 11, 12, 13), tuple(range(14, 40))])
    state, backward = random_state(generator, 40, size), random_state(generator, 40, 4 * size)
    backward = sparse_state.add_states([backward, random_state(generator, 40, 10), state])
    matrix = random_unitary(generator, layout.dimension(groups))
    for count, use_backward, weight in [(size, False, 0.0), (size, True, 1.0), (10 ** 9, True, 1.0)]:
        arguments = (state, groups, matrix, count, backward if use_backward else None, weight)
        reference, selection = layout._apply_and_select_numpy(*arguments), layout.apply_and_select(*arguments)
        assert np.array_equal(reference.state.configurations, selection.state.configurations)
        assert np.allclose(reference.state.amplitudes, selection.state.amplitudes, atol=1e-12)
        for name in ("candidate_norm", "kept_norm", "candidate_overlap", "kept_overlap"):
            assert getattr(selection, name) == pytest.approx(getattr(reference, name), rel=1e-10, abs=1e-8), name
        monkeypatch.setenv("PATHTUBE_THREADS", "1")
        single = layout.apply_and_select(*arguments)
        monkeypatch.setenv("PATHTUBE_THREADS", "5")
        several = layout.apply_and_select(*arguments)
        assert np.array_equal(single.state.amplitudes, several.state.amplitudes)
        assert single.candidate_overlap == several.candidate_overlap
    assert np.allclose(layout.density_matrix(state, groups), layout._density_matrix_numpy(state, groups), rtol=1e-10)


def test_equal_scores_are_resolved_by_the_configuration():
    layout = Layout([(0,), (1,), tuple(range(2, 12))])
    state = SparseState(np.arange(0, 400, 4), np.ones(100, dtype=complex))
    kept = layout.apply_and_select(state, (0, 1), np.eye(4), 30).state
    assert np.array_equal(kept.configurations, np.arange(0, 120, 4))


def test_rounding_errors_do_not_choose_between_equal_scores():
    layout, generator = Layout([(0,), (1,), tuple(range(2, 12))]), np.random.default_rng(2)
    configurations = np.arange(0, 400, 4)
    for apply_and_select in (layout.apply_and_select, layout._apply_and_select_numpy):
        for _ in range(5):
            amplitudes = np.where(np.arange(100) % 3 == 0, 2.0, 1.0) * (1 + 1e-14 * generator.normal(size=100))
            kept = apply_and_select(SparseState(configurations, amplitudes.astype(complex)), (0, 1), np.eye(4), 50, None, 0.0).state
            expected = np.sort(np.concatenate([np.arange(0, 100, 3), np.nonzero(np.arange(100) % 3)[0][:16]]))
            assert np.array_equal(kept.configurations, configurations[expected])


@pytest.mark.parametrize("eigenvalues", [[0.5, 0.25, 0.25, 0, 0, 0, 0, 0], [0.125] * 8, [0.9, 0.05, 0.05, 1e-12, 0, 0, 0, 0]])
def test_rounding_errors_do_not_choose_the_frame(eigenvalues):
    generator = np.random.default_rng(3)
    vectors, previous = random_unitary(generator, 8), random_unitary(generator, 8)
    density = vectors @ np.diag(eigenvalues) @ vectors.conj().T
    frames = []
    for _ in range(4):
        noise = generator.normal(size=(8, 8)) + 1j * generator.normal(size=(8, 8))
        frames.append(simulation.natural_frame(density + 1e-16 * (noise + noise.conj().T), previous))
        assert np.allclose(frames[-1].conj().T @ frames[-1], np.eye(8), atol=1e-13)
        assert np.allclose(np.diag(frames[-1].conj().T @ density @ frames[-1]).real, np.sort(eigenvalues)[::-1], atol=1e-11)
    assert all(np.allclose(frame, frames[0], atol=1e-12) for frame in frames)
