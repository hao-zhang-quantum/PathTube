"""The calculation behind the picture at the top of the home page: Feynman paths of a quantum echo on a ring of qubits. The ring starts in
|00...0> and evolves, one of the qubits is flipped, and the evolution is undone. The question is how likely qubit 0 is back in |0>.

    python make_home_data.py [qubits] [processes]          writes home_data.js; 20 qubits take a few minutes with 29 processes of 2 GB each

At every time this probability is a sum over the configurations a of the qubits, with the contributions c_a = Re chi_a* psi_a, where psi comes
from the initial state and chi from the final one. The part of the sum that goes from a to b in one step decides how often a drawn path does so.

Below the picture stands how many configurations each engine needs for an error of 10 %:
- Tracking keeps the largest amplitudes at the turning point of the echo and normalizes the state. The count is the smallest from which on the
  error stays below 10 %.
- Averaging keeps k worldlines and puts random signs in place of the others. All 2^k configurations are used in every draw of the signs. The
  count is the smallest 2^k times the number of draws at which the error of the average and its scatter together are 10 %.

The 65-qubit values are copied from the data of the tutorial."""
import base64
import json
import re
import sys
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STEPS, DURATION, PATHS, ERROR, FLIPPED = 16, 3.0, 160, 0.1, 5
FIELDS = [round(0.2 + 0.05 * k, 2) for k in range(29)]


class Ring:
    """H = -sum Z Z - field sum X in STEPS steps: half of the bonds, the field, and the other half of the bonds."""

    def __init__(self, qubits, field):
        self.qubits, self.size, self.field, dt = qubits, 1 << qubits, field, DURATION / STEPS
        self.numbers = np.arange(self.size)
        self.ones = sum((self.numbers >> q) & 1 for q in range(qubits))
        broken_bonds = self.ones[self.numbers ^ ((self.numbers >> 1) | ((self.numbers & 1) << (qubits - 1)))]
        self.half_bonds = np.exp(-0.5j * dt * (2 * broken_bonds - qubits))
        flipped = np.arange(qubits + 1)
        self.cos, self.sin = np.cos(field * dt), 1j * np.sin(field * dt)
        self.flips = self.cos ** (qubits - flipped) * self.sin ** flipped                                       # by the number of flipped qubits

    def step(self, state):
        state = state * self.half_bonds
        for q in range(self.qubits):
            pairs = state.reshape(-1, 2, 1 << q)
            zero, one = pairs[:, 0].copy(), pairs[:, 1].copy()
            pairs[:, 0], pairs[:, 1] = self.cos * zero + self.sin * one, self.sin * zero + self.cos * one
        return state * self.half_bonds

    def undo(self, state):
        """The steps are symmetric matrices, so the inverse is the complex conjugate."""
        return self.step(state.conj()).conj()

    def flip(self, state):
        return state[self.numbers ^ (1 << FLIPPED)]


class Echo(Ring):
    def __init__(self, qubits, field):
        super().__init__(qubits, field)
        self.returned = (self.numbers & 1) == 0
        self.states = [np.eye(1, self.size, dtype=complex)[0]]
        for number in range(2 * STEPS):
            state = self.states[-1]
            self.states.append(self.step(state) if number < STEPS else self.undo(self.flip(state) if number == STEPS else state))
        self.value = self.probability(self.states[-1])
        self.backward = [self.states[-1] * self.returned / self.value]
        for number in reversed(range(2 * STEPS)):
            state = self.backward[-1]
            state = self.undo(state) if number < STEPS else self.step(state)
            self.backward.append(self.flip(state) if number == STEPS else state)
        self.backward.reverse()

    def probability(self, state, other=None):
        """That qubit 0 is in |0>; between two copies if there are two."""
        return float(np.vdot(state[self.returned], (state if other is None else other)[self.returned]).real)

    def go_back(self, state):
        for _ in range(STEPS):
            state = self.undo(state)
        return state

    def contributions(self, step):
        """Their real parts add up to one."""
        return self.backward[step].conj() * self.states[step]

    def parts(self, step, a):
        """The parts of the sum that go from configuration a to every b."""
        middle = a ^ (1 << FLIPPED) if step == STEPS else a
        to = self.half_bonds * self.flips[self.ones[self.numbers ^ middle]] * self.half_bonds[middle]
        return (self.backward[step + 1].conj() * (to if step < STEPS else to.conj()) * self.states[step][a]).real


def tracking(echo):
    """The configurations that the tracking engine needs."""
    psi = echo.flip(echo.states[STEPS])
    largest = np.argsort(-np.round(abs(psi), 12), kind="stable")

    def is_wrong(count):
        kept = np.zeros_like(psi)
        kept[largest[:count]] = psi[largest[:count]]
        return abs(echo.probability(echo.go_back(kept / np.linalg.norm(kept))) / echo.value - 1) > ERROR

    counts = sorted({int(round(2 ** (k / 2))) for k in range(2 * echo.qubits)})
    wrong = [count for count in counts if is_wrong(count)]
    if not wrong:
        return 1
    low, high = wrong[-1], min([count for count in counts if count > wrong[-1]], default=echo.size)
    while high > 1.03 * low + 1:
        middle = int(round(np.sqrt(low * high)))
        low, high = (middle, high) if is_wrong(middle) else (low, middle)
    return high


def averaging(echo, most=14, draws=64):
    """The configurations that the averaging engine needs, and how many worldlines it keeps."""
    import pathtube as pt
    from pathtube.averaging import Averaging

    ring, dt = pt.Qubits(echo.qubits), DURATION / STEPS
    half_bond = np.diag(np.exp(0.5j * dt * np.array([1, -1, -1, 1])))
    bonds = [pt.gates.unitary(half_bond, q, (q + 1) % echo.qubits) for q in range(echo.qubits)]
    layers = [*bonds, *[pt.gates.rotation_x(q, -2 * echo.field * dt) for q in range(echo.qubits)], *bonds] * STEPS
    engine = Averaging(pt.otoc(pt.Circuit(layers), ring.pauli_x[FLIPPED], ring.pauli_z[0], ring.all_zeros()), 4e9)
    needs = []
    for kept in range(len(engine.worldlines.connected), most + 1):
        values = (1 + engine.values(engine.worldlines.ranking[:kept], draws)) / 2 / echo.value - 1
        if abs(values.mean()) < ERROR:
            needs.append((2 ** kept * max(1, int(np.ceil(values.var() / (ERROR ** 2 - values.mean() ** 2)))), kept))
    return min(needs)


def calculate(qubits, field):
    """Everything about one field but the paths: the sizes of the contributions, the probability, and the needs."""
    echo = Echo(qubits, field)
    assert np.allclose([echo.contributions(step).real.sum() for step in range(2 * STEPS + 1)], 1)
    contributions = sum(abs(echo.contributions(step).real) for step in range(2 * STEPS + 1))
    return contributions, echo.value, tracking(echo), *averaging(echo)


def draw(qubits, order, field):
    """PATHS paths, at every second step. The random numbers are the same for every field and `order` lists the configurations from top to bottom,
    so that a path moves little when the field changes little."""
    echo, random = Echo(qubits, field), np.random.default_rng(4).random((PATHS, 2 * STEPS))
    found = np.zeros((PATHS, 2 * STEPS + 1), dtype=int)
    for step in range(2 * STEPS):
        for a in np.unique(found[:, step]):
            here = found[:, step] == a
            sums = np.cumsum(abs(echo.parts(step, a))[order])
            found[here, step + 1] = order[np.minimum(echo.size - 1, np.searchsorted(sums, random[here, step] * sums[-1], side="right"))]
    assert not (found[:, -1] & 1).any()
    return found[:, 2::2]


def main(qubits=20, processes=4):
    size = 1 << qubits
    with get_context("fork").Pool(processes) as pool:
        results = pool.map(partial(calculate, qubits), FIELDS, chunksize=1)
        total = np.round(sum(result[0] for result in results), 12)                       # rounded, since many are equal by symmetry
        ranks = np.argsort(-total, kind="stable")                                        # the largest contributions sit in the middle
        paths = pool.map(partial(draw, qubits, np.concatenate([ranks[0::2][::-1], ranks[1::2]])), FIELDS, chunksize=1)
    for field, (_, value, *needs, kept) in zip(FIELDS, results):
        print(f"field {field:.2f}: probability {value:.4f}, configurations needed of {size}: tracking {needs[0]}, "
              f"averaging {needs[1]} with {kept} worldlines", flush=True)
    rank = np.empty(size, dtype=int)
    rank[ranks] = np.arange(size)
    height = np.where(rank % 2, 1, -1) * np.sqrt((rank + 1) // 2 / (size / 2))                                  # between -1 and 1
    rows = np.round(127 + 127 * height[np.array(paths)]).astype(np.uint8)
    google = json.loads(re.search(r'"boss":(\{.*?\})', (HERE / "tutorial" / "tutorial_data.js").read_text()).group(1))
    needs = {name: [result[place] for result in results] for place, name in enumerate(("tracking", "averaging", "kept"), 2)}
    data = {"qubits": qubits, "steps": STEPS, "paths": PATHS, "fields": FIELDS, **needs,
            "rows": base64.b64encode(rows.tobytes()).decode(), "echo": {name: [round(v, 4) for v in values] for name, values in google.items()}}
    (HERE / "home_data.js").write_text(f"window.HOME = {json.dumps(data, separators=(',', ':'))};\n")
    return np.array(paths), rank


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
