/* The complete state vector of a few qubits, for the playground. Qubit 0 is the lowest bit of a configuration, and 0 means spin up. */
window.StateVector = (function () {
  "use strict";

  /* model: { qubits, bonds: [[i, j]], J: [x, y, z], h: [x, z], start: [[a, b]] real amplitudes of up and down for every qubit } */
  function start(model) {
    const size = 1 << model.qubits, re = new Float64Array(size), im = new Float64Array(size);
    for (let a = 0; a < size; a++) { let v = 1; for (let q = 0; q < model.qubits; q++) v *= model.start[q][(a >> q) & 1]; re[a] = v; }
    return { re, im, size };
  }

  /* exp(-i t (Jx XX + Jy YY + Jz ZZ)): parallel spins mix with strength Jx - Jy, opposite ones with Jx + Jy */
  function bond(state, i, j, J, t) {
    const p = 1 << i, q = 1 << j, C = Math.cos(J[2] * t), S = Math.sin(J[2] * t), parallel = (J[0] - J[1]) * t, opposite = (J[0] + J[1]) * t;
    mix(state, p | q, 0, p | q, Math.cos(parallel), Math.sin(parallel), C, S);
    mix(state, p | q, p, q, Math.cos(opposite), Math.sin(opposite), C, -S);
  }

  /* (C - i S) (c - i s X) on the pairs of configurations that agree except for the bits `both`, which are `first` in one and `second` in the other */
  function mix({ re, im, size }, both, first, second, c, s, C, S) {
    for (let k = 0; k < size; k++) {
      if (k & both) continue;
      const a = k | first, b = k | second, ra = re[a], ia = im[a], rb = re[b], ib = im[b];
      const ar = c * ra + s * ib, ai = c * ia - s * rb, br = c * rb + s * ia, bi = c * ib - s * ra;
      re[a] = C * ar + S * ai; im[a] = C * ai - S * ar; re[b] = C * br + S * bi; im[b] = C * bi - S * br;
    }
  }

  /* exp(-i t (hx X + hz Z)) */
  function field(state, i, h, t) {
    const { re, im, size } = state, p = 1 << i, n = Math.hypot(h[0], h[1]);
    if (n === 0) return;
    const c = Math.cos(n * t), s = Math.sin(n * t), x = s * h[0] / n, z = s * h[1] / n;
    for (let a = 0; a < size; a++) if (!(a & p)) {
      const b = a | p, r0 = re[a], i0 = im[a], r1 = re[b], i1 = im[b];
      re[a] = c * r0 + z * i0 + x * i1; im[a] = c * i0 - z * r0 - x * r1;
      re[b] = c * r1 - z * i1 + x * i0; im[b] = c * i1 + z * r1 - x * r0;
    }
  }

  function magnetization({ re, im, size }, qubits) {
    const z = new Float64Array(qubits);
    for (let a = 0; a < size; a++) { const w = re[a] * re[a] + im[a] * im[a]; for (let q = 0; q < qubits; q++) z[q] += (a >> q) & 1 ? -w : w; }
    return Array.from(z);
  }

  /* The magnetization of all qubits at `points` + 1 times up to `duration`, with `substeps` second-order steps in between */
  function evolve(model, duration, points, substeps) {
    const state = start(model), t = duration / points / substeps, found = [magnetization(state, model.qubits)];
    const fields = s => { for (let q = 0; q < model.qubits; q++) field(state, q, model.h, s); };
    for (let k = 0; k < points; k++) {
      for (let s = 0; s < substeps; s++) {
        fields(t / 2);
        model.bonds.forEach(([i, j]) => bond(state, i, j, model.J, t / 2));
        [...model.bonds].reverse().forEach(([i, j]) => bond(state, i, j, model.J, t / 2));
        fields(t / 2);
      }
      found.push(magnetization(state, model.qubits));
    }
    return found;
  }
  return { evolve };
})();
