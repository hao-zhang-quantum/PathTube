/* The averaging engine on a 12-qubit echo, computed live in the browser.
   A random circuit U scrambles the state, the butterfly B flips one qubit, U is undone, and M = Z of another qubit is measured:
   C2 = <0| U^ B U  M  U^ B U |0>, the first-order OTOC. The configurations are selected at the waist, on the state B U|0>. */
(function (root) {
  "use strict";
  const N = 12, D = 1 << N, LAYERS = 9;
  function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  function circuit(seed) {
    const r = rng(seed), ops = [];
    for (let l = 0; l < LAYERS; l++) {
      for (let q = 0; q < N; q++) {                                   // random SU(2): [a, -b*; b, a*]
        const t = Math.asin(Math.sqrt(r())), f = 2 * Math.PI * r(), g = 2 * Math.PI * r();
        ops.push({ q, a: [Math.cos(t) * Math.cos(f), Math.cos(t) * Math.sin(f)], b: [Math.sin(t) * Math.cos(g), Math.sin(t) * Math.sin(g)] });
      }
      for (let q = l % 2; q + 1 < N; q += 2) ops.push({ j: q, k: q + 1, th: Math.PI / 4 * (0.55 + 0.45 * r()) });   // exp(i theta Z_j Z_k)
    }
    return ops;
  }
  function apply(v, op, dag) {
    const re = v.re, im = v.im;
    if (op.th !== undefined) {
      const c = Math.cos(op.th), s = dag ? -Math.sin(op.th) : Math.sin(op.th);
      for (let i = 0; i < D; i++) { const z = ((i >> op.j) ^ (i >> op.k)) & 1 ? -s : s, x = re[i], y = im[i]; re[i] = c * x - z * y; im[i] = c * y + z * x; }
      return;
    }
    const sgn = dag ? -1 : 1, ar = op.a[0], ai = sgn * op.a[1], br = sgn * op.b[0], bi = sgn * op.b[1], h = 1 << op.q;
    for (let i = 0; i < D; i += 2 * h) for (let p = i; p < i + h; p++) {
      const q = p + h, xr = re[p], xi = im[p], yr = re[q], yi = im[q]; let cr = br, ci = bi;
      re[p] = ar * xr - ai * xi - (cr * yr + ci * yi); im[p] = ar * xi + ai * xr - (cr * yi - ci * yr);
      re[q] = cr * xr - ci * xi + (ar * yr + ai * yi); im[q] = cr * xi + ci * xr + (ar * yi - ai * yr);
    }
  }
  const zero = () => ({ re: new Float64Array(D), im: new Float64Array(D) });
  const copy = v => ({ re: v.re.slice(), im: v.im.slice() });
  function prepare(seed, b, m) {
    const ops = circuit(seed), v = zero(); v.re[0] = 1; for (const o of ops) apply(v, o, false);
    const w = zero(); for (let i = 0; i < D; i++) { w.re[i] = v.re[i ^ (1 << b)]; w.im[i] = v.im[i ^ (1 << b)]; }
    const amp = new Float64Array(D); for (let i = 0; i < D; i++) amp[i] = Math.hypot(w.re[i], w.im[i]);
    const E = { ops, waist: w, amp, m, order: Array.from(amp.keys()).sort((x, y) => amp[y] - amp[x]) }; E.exact = overlap(E, back(E, w), back(E, w)); return E;
  }
  function back(E, v) { const u = copy(v); for (let i = E.ops.length - 1; i >= 0; i--) apply(u, E.ops[i], true); return u; }
  function overlap(E, A, B) { let s = 0; for (let i = 0; i < D; i++) { const z = (i >> E.m) & 1 ? -1 : 1; s += z * (A.re[i] * B.re[i] + A.im[i] * B.im[i]); } return s; }
  function threshold(E, m) {                                           // lambda with sum min(1, |psi|/lambda) = m
    let lo = 0, hi = E.amp.reduce((a, b) => a + b, 0) / m * 1.01;
    for (let t = 0; t < 60; t++) { const l = (lo + hi) / 2; let s = 0; for (let i = 0; i < D; i++) s += Math.min(1, E.amp[i] / l); if (s > m) lo = l; else hi = l; }
    return (lo + hi) / 2;
  }
  function randomCopy(E, lam, r) {
    const u = zero(), kept = new Uint8Array(D);
    for (let i = 0; i < D; i++) { const p = Math.min(1, E.amp[i] / lam); if (r() < p) { kept[i] = 1; u.re[i] = E.waist.re[i] / p; u.im[i] = E.waist.im[i] / p; } }
    return { u, kept };
  }
  function roll(E, m, r) {
    const lam = threshold(E, m), a = randomCopy(E, lam, r), b = randomCopy(E, lam, r);
    return { value: overlap(E, back(E, a.u), back(E, b.u)), keptA: a.kept, keptB: b.kept };
  }
  function dropSmallest(E, m) {
    const u = zero(), kept = new Uint8Array(D); for (let t = 0; t < m; t++) { const i = E.order[t]; kept[i] = 1; u.re[i] = E.waist.re[i]; u.im[i] = E.waist.im[i]; }
    const v = back(E, u); return { value: overlap(E, v, v), keptA: kept };
  }
  root.PTEngine = { N, D, rng, prepare, roll, dropSmallest };
  if (typeof module !== "undefined") module.exports = root.PTEngine;
})(typeof window === "undefined" ? globalThis : window);
