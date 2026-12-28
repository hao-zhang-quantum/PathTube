/* The playground: a lattice that can be edited, couplings, the evolution of the state vector, and the script for the same calculation. */
(function () {
  "use strict";
  const G = window.Gallery, { COL, el, show } = G, box = document.getElementById("lab"), made = document.getElementById("made");
  const DURATION = 3, POINTS = 60, times = [...Array(POINTS + 1).keys()].map(k => k * DURATION / POINTS);
  G.titles();

  // ---- lattices: positions from 0 to 1, and bonds
  const ring = (n, bonds) => ({ at: [...Array(n).keys()].map(k => [.5 + .4 * Math.sin(2 * Math.PI * k / n), .5 - .4 * Math.cos(2 * Math.PI * k / n)]),
    bonds });
  const grid = (rows, columns, diagonal) => {
    const at = [], bonds = [];
    for (let r = 0; r < rows; r++) for (let c = 0; c < columns; c++) {
      at.push([.5 + (c - (columns - 1) / 2) * .24, .5 + (r - (rows - 1) / 2) * .28]);
      if (c + 1 < columns) bonds.push([r * columns + c, r * columns + c + 1]);
      if (r + 1 < rows) bonds.push([r * columns + c, r * columns + c + columns]);
      if (diagonal && c + 1 < columns && r + 1 < rows) bonds.push([r * columns + c, r * columns + c + columns + 1]);
    }
    return { at, bonds };
  };
  const all = n => { const b = []; for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) b.push([i, j]); return b; };
  const LATTICES = {
    ring: () => ring(10, [...Array(10).keys()].map(k => [k, (k + 1) % 10].sort((a, b) => a - b))),
    square: () => grid(3, 4, false), triangular: () => grid(3, 4, true), all: () => ring(8, all(8)), empty: () => ring(10, []) };
  const MODELS = { ising: { J: [0, 0, -1], h: [-1, 0] }, heisenberg: { J: [.25, .25, .25], h: [0, 0] }, xy: { J: [.5, .5, 0], h: [0, 0] } };

  let lattice = LATTICES.square(), J = [...MODELS.ising.J], h = [...MODELS.ising.h], begin = "up", chosen = 5, first = null, Z = [], late = 0;

  // ---- page
  const row = el("div", { className: "row two" }), top = el("div", { className: "ctl" }), numbers = el("div", { className: "ctl" }),
    notes = el("div", { className: "keys" });
  box.append(row, notes, top, numbers);
  const left = G.figure(row, "Magnetization \u27e8Z\u27e9 of every qubit", 200, 170),
    right = G.figure(row, "Magnetization of the selected qubit over time", 230, 160);
  const spots = () => lattice.at.map(([x, y]) => [Math.round(x * 200), Math.round(y * 170)]);

  function draw() {
    const t = time.index, s = spots(), g = left.g, v = Z.map(z => z[chosen]);
    G.clear(g); lattice.bonds.forEach(([a, b]) => G.line(g, ...s[a], ...s[b], COL.axis));
    s.forEach((q, i) => {
      if (i === first) G.tile(g, ...q, 19, COL.bg, COL.cyan); else if (i === chosen) G.tile(g, ...q, 17, COL.bg, COL.white);
      G.spin(g, ...q, 13, Z[t][i]);
    });
    left.read.innerHTML = first === null ? `<strong>${show(v[t], 4)}</strong>qubit ${chosen}, at t = ${times[t].toFixed(2)}`
      : `<strong>Qubit ${first}</strong>Click on another qubit to add or remove a bond, or on the same one to select it only.`;
    G.chart(right.canvas,
      { x: [0, DURATION], y: [-1, 1], xt: [0, 1, 2, 3].map(x => [x, String(x)]), yt: [[-1, "-1"], [0, "0"], [1, "1"]], at: times[t],
        series: [{ x: times, y: v, color: COL.cyan }] });
    right.read.textContent = `${lattice.at.length} qubits, ${lattice.bonds.length} bonds, ${2 ** lattice.at.length} amplitudes`;
  }
  const amplitudes = () => lattice.at.map((_, q) => begin === "x" ? [Math.SQRT1_2, Math.SQRT1_2] : begin === "up" || q % 2 === 0 ? [1, 0] : [0, 1]);
  function compute() {
    Z = window.StateVector.evolve({ qubits: lattice.at.length, bonds: lattice.bonds, J, h, start: amplitudes() }, DURATION, POINTS,
      Math.ceil(6 * Math.max(1, ...J.map(Math.abs), ...h.map(Math.abs))));
    chosen = Math.min(chosen, lattice.at.length - 1); draw(); write();
  }
  const soon = () => { clearTimeout(late); late = setTimeout(compute, 120); };

  // ---- the script
  function write() {
    const n = lattice.at.length, terms = ["x", "y", "z"].map((name, k) => [J[k], `${name}[i] * ${name}[j]`]).filter(([c]) => c),
      fields = [[h[0], "sum(x)"], [h[1], "sum(z)"]].filter(([c]) => c);
    const times_ = ([c, what]) => c === 1 ? what : c === -1 ? `-${what}` : `${c} * ${what}`, parts = [];
    if (terms.length && lattice.bonds.length) parts.push(`sum(${terms.map(times_).join(" + ")} for i, j in bonds)`);
    fields.forEach(f => parts.push(times_(f)));
    const state = begin === "up" ? "qubits.all_zeros()" : begin === "x" ? `qubits.product_state([[1, 1]] * ${n})`
      : `qubits.computational_basis_state("${"01".repeat(n).slice(0, n)}")`;
    let bonds = lattice.bonds.map(([a, b]) => `(${a}, ${b})`), lines = [""];
    bonds.forEach((b, i) => {
      const s = b + (i + 1 < bonds.length ? ", " : ""); if ((lines[lines.length - 1] + s).length > 100) lines.push(""); lines[lines.length - 1] += s;
    });
    made.textContent = !parts.length ? "Without a coupling or a field nothing happens. Add one of them."
      : time.index === 0 ? "At time 0 the qubits are in their initial state. Move the time slider to get a script." : [
      "import pathtube as pt", "", `qubits = pt.Qubits(${n})`, "x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z",
        `bonds = [${lines.map(l => l.trimEnd()).join("\n         ")}]`, "",
      `hamiltonian = ${parts.join(" + ")}`, `initial_state = ${state}`,
        `evolution = pt.time_evolution(hamiltonian, duration=${times[time.index]})`, "",
      `result = pt.expectation(z[${chosen}], initial_state, evolution).compute(target_error=0.001)`,
        "print(result)"].join("\n").replace(/ \+ -/g, " - ");
  }

  // ---- controls
  const time = G.slider(top, "Time", times, 20, t => t.toFixed(2), () => { draw(); write(); });
  G.player(top, time);
  G.buttons(numbers, "Lattice", [["Ring", "ring"], ["Square", "square"], ["Triangular", "triangular"], ["All to all", "all"], ["No bonds", "empty"]],
    "square", name => { lattice = LATTICES[name](); first = null; compute(); });
  G.buttons(numbers, "Initial state", [["All up", "up"], ["Alternating", "alternating"], ["All along x", "x"]], begin,
    v => { begin = v; compute(); });
  const fill = [], inputs = el("div", { className: "seg" });
  G.buttons(numbers, "Start from a model", [["Ising", "ising"], ["Heisenberg", "heisenberg"], ["XY", "xy"]], "ising", name => {
    J = [...MODELS[name].J]; h = [...MODELS[name].h]; fill.forEach(f => f()); compute();
  });
  inputs.append(el("span", {}, "Couplings and fields"));
  [["Jx", J, 0], ["Jy", J, 1], ["Jz", J, 2], ["hx", h, 0], ["hz", h, 1]].forEach(([name, , k], place) => {
    const label = el("label", { style: "flex: none" }, `${name} `), input = el("input", { type: "number", step: .25, min: -4, max: 4 }),
      list = () => place < 3 ? J : h;
    fill.push(() => { input.value = list()[k]; }); label.append(input); inputs.append(label);
    input.oninput = () => { const v = parseFloat(input.value); if (Number.isFinite(v)) { list()[k] = Math.max(-4, Math.min(4, v)); soon(); } };
  });
  inputs.addEventListener("change", () => fill.forEach(f => f()));                        // shows the value that is used, between -4 and 4
  numbers.append(inputs); fill.forEach(f => f());
  notes.innerHTML = G.scale(G.UPDOWN, "down \u22121", "+1 up");
  G.pointer(left.canvas, spots, 14, () => {}, i => {
    if (first === null) { first = i; chosen = i; draw(); write(); return; }
    if (first !== i) {
      const pair = [first, i].sort((a, b) => a - b), k = lattice.bonds.findIndex(b => b[0] === pair[0] && b[1] === pair[1]);
      if (k < 0) lattice.bonds.push(pair); else lattice.bonds.splice(k, 1);
    }
    first = null; compute();
  });
  compute();
})();
