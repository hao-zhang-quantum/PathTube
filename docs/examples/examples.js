/* The page of one example: the picture of scenes.js with its controls,
  and the curves next to it. The page names the example in <main data-example>. */
(function () {
  "use strict";
  const G = window.Gallery, S = window.scenes, DATA = window.DATA, { COL, UPDOWN, RAMP, show, legend, scale } = G, CUT = 0.1;
  const box = document.getElementById("play"); G.titles(); if (!box) return;
  const row = G.el("div", { className: "row two" }), controls = G.el("div", { className: "ctl" }), notes = G.el("div", { className: "keys" });
  box.append(row, notes, controls);
  const name = document.querySelector("main").dataset.example, D = DATA[name], SPIN = scale(UPDOWN, "down \u22121", "+1 up") + G.UNKNOWN;
  const pm = (v, e, digits = 3) => e === null ? `${show(v, digits)}, error unknown`
    : `${show(v, digits)} \u00b1 ${Math.max(e, 10 ** -digits).toFixed(digits)}`;
  const tenths = (from, to, by) => { const t = []; for (let x = from; x <= to + 1e-9; x += by) t.push([x, String(+x.toFixed(2))]); return t; };
  const UNIT = [[-1, "-1"], [-.5, "-0.5"], [0, "0"], [.5, "0.5"], [1, "1"]], PAIR = [COL.cyan, COL.orange, COL.violet, COL.blue];

  /* Lattice on the left, one curve per site class on the right, a slider for the time, and buttons for a parameter. */
  function lattice({ title, curve, options, first, label, option, site, y = [-1, 1], yt = UNIT, xt, value, sites, key, extra }) {
    const left = G.figure(row, title, 190, 160), right = G.figure(row, curve, 230, 160); let chosen = first, over = null, places = [], sticky = site;
    const draw = () => {
      const t = time.index, i = over === null ? sticky : over; places = S[name](left.g, t / (D.times.length - 1), option(chosen));
      const [v, e] = value(chosen, i);
      left.read.innerHTML = `<strong>${pm(v[t], e[t])}</strong>${sites(i)}`;
      G.chart(right.canvas,
        { x: [0, D.times[D.times.length - 1]], y, xt, yt, cut: CUT, at: D.times[t], series: extra ? extra(chosen, i, v, e)
          : [{ x: D.times, y: v, e, color: COL.cyan }] });
      right.read.innerHTML = e[t] !== null && e[t] <= CUT ? ""
        : `Here the estimated error is larger than ${CUT}. The curve ends where that happens first.`;
    };
    const time = G.slider(controls, "Time", D.times, Math.round(D.times.length * .4), t => t.toFixed(2), draw);
    G.buttons(controls, label, options, first, v => { chosen = v; draw(); }); G.player(controls, time);
    G.pointer(left.canvas, () => places, 16, i => { over = i; draw(); }, i => { sticky = i; draw(); }); G.follow(right.canvas, time, D.times);
    notes.innerHTML = key; draw();
  }
  const cell = q => `(${Math.floor(q / 7) + 1}, ${q % 7 + 1})`;
  const place = n => i => `site in row ${Math.floor(i / n) + 1}, column ${i % n + 1}`;

  const pages = {
    ising_quench: () => lattice({ title: "Magnetization \u27e8Z\u27e9 of every spin", curve: "Magnetization of the selected spin over time",
      options: [["0.5", 0.5], ["1", 1], ["2", 2], ["3", 3]], first: 3, label: "Field h",
      option: field => ({ field }), site: 14, xt: tenths(0, .8, .2), sites: place(6), key: SPIN,
        value: (h, i) => [D.v[h][S.square(i).k], D.e[h][S.square(i).k]] }),
    triangular_lattice: () => { const skew = i => {
      let r = Math.floor(i / 6), c = i % 6; if (r > c) [r, c] = [c, r]; if (c > 5 - r) [r, c] = [5 - c, 5 - r]; return [0, 6, 10][r] + c - r;
    };
      lattice({ title: "Magnetization \u27e8Z\u27e9 of every spin", curve: "Magnetization of the selected spin over time",
        options: [["0, square", 0], ["0.5", 0.5], ["1, triangular", 1], ["1.5", 1.5]], first: 1, label: "Coupling on the diagonal, J\u2032/J",
        option: diagonal => ({ diagonal }), site: 14, xt: tenths(0, 1.6, .4), sites: place(6), key: SPIN
          + legend([[COL.cyan, "this lattice"], [COL.white, "square lattice", 1]]), value: (d, i) => [D.v[d][skew(i)], D.e[d][skew(i)]],
        extra: (d, i, v, e) => [{ x: D.times, y: D.v[0][skew(i)], e: D.e[0][skew(i)].map(x => x > CUT ? null : 0), color: COL.white, dash: 1 },
          { x: D.times, y: v, e, color: COL.cyan }] });
        },
    kitaev_honeycomb: () => {
      const left = G.figure(row, "Correlation on every bond", 190, 200),
        right = G.figure(row, "Share of the energy on the x, y and z bonds", 230, 160);
      let K = "1 1 1", over = null, spots = [];
      const totals = k => {
        const c = k.split(" ").map(Number), sum = part => D.times.map((_, t) => D.v[k][part].reduce((a, v) => a + v[t], 0)), x = sum("x"),
          y = sum("y"), z = sum("z"), all = D.bonds.z.length * c[2];
        const errors = (part, t) => D.e[k][part].reduce((a, e) => a + (e[t] === null ? Infinity : e[t]), 0);
        const error = (part, i) => D.times.map((_, t) => errors(part, t) * c[i] / all);
        return { x: x.map(v => v * c[0] / all), y: y.map(v => v * c[1] / all), z: z.map(v => v * c[2] / all),
          ex: error("x", 0), ey: error("y", 1), ez: error("z", 2), sum: x.map((v, t) => (v * c[0] + y[t] * c[1] + z[t] * c[2]) / all) };
      };
      const draw = () => { const t = time.index, T = totals(K); spots = S.kitaev_honeycomb(left.g, t / 30, { couplings: K, marked: over });
        const b = spots.bonds[over === null ? spots.central : over];
        const v = D.v[K][b.kind][b.k][t], e = D.e[K][b.kind][b.k][t], good = e !== null && e <= CUT;
        left.read.innerHTML = `<strong>${good ? pm(v, e) : v.toFixed(3).replace("-", "\u2212")}</strong>`
          + `\u27e8${b.kind.toUpperCase().repeat(2)}\u27e9 on ${over === null ? "a bond in the middle" : "this " + b.kind + " bond"}`
          + (good ? "" : ", <b>not accurate any more</b>");
        G.chart(right.canvas,
          { x: [0, .6], y: [0, 1.1], xt: tenths(0, .6, .2), yt: [[0, "0"], [.5, "0.5"], [1, "1"]], at: D.times[t], cut: CUT,
            series: [{ x: D.times, y: T.sum, color: COL.white, dash: 1 }, { x: D.times, y: T.x, e: T.ex, color: S.BOND.x },
              { x: D.times, y: T.y, e: T.ey.map(e => e > CUT ? null : 0), color: S.BOND.y, dash: 1 }, { x: D.times, y: T.z, e: T.ez, color: S.BOND.z }] });
        right.read.innerHTML = `<strong>${T.sum[t].toFixed(4)}</strong>sum of the three. The energy is conserved.`; };
      const time = G.slider(controls, "Time", D.times, 12, t => t.toFixed(2), draw);
      G.buttons(controls, "Couplings Kx, Ky, Kz", [["1, 1, 1", "1 1 1"], ["0.4, 0.4, 1", "0.4 0.4 1"], ["1, 1, 0.2", "1 1 0.2"]], K,
        v => { K = v; draw(); });
      G.player(controls, time);
      G.pointer(left.canvas, () => spots, 14, i => { over = i; draw(); }); G.follow(right.canvas, time, D.times);
      notes.innerHTML = legend([[S.BOND.x, "x bonds"], [S.BOND.y, "y bonds"], [S.BOND.z, "z bonds"], [COL.white, "sum", 1]])
        + "<span>The thicker the bond, the stronger the correlation. Bonds with an error above 0.1 stay dark.</span>";
      draw(); },
    kagome_quench: () => {
      const left = G.figure(row, "A part of the lattice. The arrows are as long as the magnetization of a spin", 190, 160),
        right = G.figure(row, "Magnetization in the middle, along the direction of the start", 230, 160);
      const names = ["kagome", "triangular"], T = D.kagome.times; let chosen = "kagome";
      const draw = () => { const t = time.index, C = D[chosen]; S.kagome_quench(left.g, t / (T.length - 1), { lattice: chosen });
        left.read.innerHTML = `<strong>${pm(C.v[t], C.e[t])}</strong>`;
        G.chart(right.canvas, { x: [0, 1.6], y: [-.2, 1], xt: tenths(0, 1.6, .4), yt: [[0, "0"], [.5, "0.5"], [1, "1"]], at: T[t], cut: CUT,
          series: names.map((k, i) => ({ x: D[k].times, y: D[k].v, e: D[k].e, color: PAIR[i] })) });
        const known = k => D[k].e[t] !== null && D[k].e[t] <= CUT;
        right.read.innerHTML = names.map(k => `${k} <b>${known(k) ? show(D[k].v[t]) : "error above 0.1"}</b>`).join(", "); };
      const time = G.slider(controls, "Time", T, 10, t => t.toFixed(2), draw);
      G.buttons(controls, "Lattice", names.map(k => [k, k]), chosen, v => { chosen = v; draw(); });
      G.player(controls, time); G.follow(right.canvas, time, T);
      notes.innerHTML = legend(names.map((k, i) => [PAIR[i], k])); draw(); },
    kicked_ising_127: () => {
      const left = G.figure(row, "Magnetization \u27e8Z\u27e9 of every qubit", 190, 160),
        right = G.figure(row, "Average over all qubits, against the angle in degrees", 230, 160);
      let steps = 5, over = null, spots = []; const mean = v => v.reduce((a, b) => a + b, 0) / v.length;
      const draw = () => { const k = angle.index, i = over === null ? 62 : over; spots = S.kicked_ising_127(left.g, k / 16, { steps, marked: i });
        left.read.innerHTML = `<strong>${show(D.v[steps - 1][k][i], 4)}</strong>qubit ${i}`;
        const lines = [1, 2, 3, 4, 5].filter(n => n !== steps).concat([steps]);                          // the selected one on top
        G.chart(right.canvas, { x: [0, 90], y: [-.4, 1], xt: [0, 30, 60, 90].map(x => [x, String(x)]), yt: [[0, "0"], [.5, "0.5"], [1, "1"]],
          at: D.degrees[k], series: lines.map(n => ({ x: D.degrees, y: D.v[n - 1].map(mean), color: n === steps ? COL.cyan : COL.dim })) });
        right.read.innerHTML = `<strong>${show(mean(D.v[steps - 1][k]), 4)}</strong>average after ${steps} step${steps > 1 ? "s" : ""}`; };
      const angle = G.slider(controls, "Angle", D.degrees, 5, d => `${d.toFixed(1)}\u00b0`, draw);
      G.buttons(controls, "Steps", [1, 2, 3, 4, 5].map(n => [String(n), n]), steps, v => { steps = v; draw(); }); G.player(controls, angle);
      G.pointer(left.canvas, () => spots, 10, i => { over = i; draw(); }); G.follow(right.canvas, angle, D.degrees);
      notes.innerHTML = scale(UPDOWN, "\u22121", "+1") + legend([[COL.cyan, "selected number of steps"], [COL.dim, "the others"]]); draw(); },
    long_range_ions: () => {
      const left = G.figure(row, "Correlation with the ion in the middle: now (top), and over time, upwards (below)", 190, 160),
        right = G.figure(row, "Correlation over time, for ions at distance 2, 4 and 8", 230, 160);
      let power = 3, over = null, spots = [];
      const draw = () => { const t = time.index; spots = S.long_range_ions(left.g, t / 60, { power }); const d = over === null || over === 8 ? 4
        : Math.abs(over - 8);
        left.read.innerHTML = `<strong>${pm(D.v[power][d - 1][t], D.e[power][d - 1][t], 4)}</strong>at distance ${d}`;
        G.chart(right.canvas,
          { x: [0, 1.5], y: [-.05, .6], xt: tenths(0, 1.5, .5), yt: [[0, "0"], [.2, "0.2"], [.4, "0.4"], [.6, "0.6"]], at: D.times[t],
            series: [2, 4, 8].map((r, i) => ({ x: D.times, y: D.v[power][r - 1], color: PAIR[i] })) });
        const reached = D.times.find((_, i) => D.v[power][7][i] > .01);
        right.read.innerHTML = reached === undefined ? "The correlation at distance 8 stays below 0.01 during this time."
          : `The correlation at distance 8 passes 0.01 at <b>t = ${reached.toFixed(2)}</b>.`;
        };
      const time = G.slider(controls, "Time", D.times, 30, t => t.toFixed(2), draw);
      G.buttons(controls, "Interaction 1 / r<sup>n</sup> with n =", [["1", 1], ["2", 2], ["3, dipoles", 3], ["6, van der Waals", 6]], power,
        v => { power = v; draw(); });
      G.player(controls, time);
      G.pointer(left.canvas, () => spots, 12, i => { over = i; draw(); }); G.follow(right.canvas, time, D.times);
      notes.innerHTML = scale(RAMP.violet, "0.001", "1") + legend([2, 4, 8].map((r, i) => [PAIR[i], `distance ${r}`])); draw(); },
    maxcut_qaoa: () => {
      const left = G.figure(row, "Click on an edge to see which qubits decide about it", 230, 200),
        right = G.figure(row, "How likely every edge is cut", 230, 160);
      let layers = 2, marked = 30, spots = [];
      const draw = () => { spots = S.maxcut_qaoa(left.g, 1, { layers, marked }); const v = D.v[layers - 1],
        cone = S.causalCone(D.edges, marked, layers), order = v.map((_, i) => i).sort((a, b) => v[a] - v[b]),
          mean = v.reduce((a, b) => a + b, 0) / 72;
        left.read.innerHTML = `<strong>${v[marked].toFixed(4)}</strong>probability that the white edge is cut. It depends on ${cone.nodes.size} of 48 qubits (cyan part).`;
        G.chart(right.canvas,
          { x: [0, 72], y: [.5, .9], xt: [[0, "0"], [36, "36"], [72, "72"]], yt: [[.5, "0.5"], [.6, "0.6"], [.7, "0.7"], [.8, "0.8"], [.9, "0.9"]],
            series: [{ x: [0, 72], y: [mean, mean], color: COL.white, dash: 1 },
              { x: order.map((_, i) => i), y: order.map(i => v[i]), color: COL.orange, dots: 1 },
                { x: [order.indexOf(marked)], y: [v[marked]], color: COL.white, dots: 1 }] });
        right.read.innerHTML = `<strong>${(72 * mean).toFixed(1)} of 72</strong>edges are cut on average, a share of ${mean.toFixed(4)}`; };
      G.buttons(controls, "Layers of the circuit", [["1", 1], ["2", 2]], layers, v => { layers = v; draw(); });
      G.pointer(left.canvas, () => spots, 14, () => {}, i => { marked = i; draw(); });
      notes.innerHTML = legend([[COL.orange, "edges, sorted"], [COL.white, "average", 1]]); draw(); },
    two_magnons: () => {
      const left = G.figure(row, "Probability that a spin is flipped", 190, 160),
        right = G.figure(row, "Probability to find a flip on one of the two starting sites", 230, 160);
      let a = 1, over = null, spots = [];
      const k = i => (i >> 3) * 4 + Math.min(i % 8, 7 - i % 8), all = [0, 1, 2, 5];
      const draw = () => { const t = time.index, i = over === null ? 27 : over; spots = S.two_magnons(left.g, t / 60, { attraction: a });
        left.read.innerHTML = `<strong>${D.v[a][k(i)][t].toFixed(4)}</strong>${place(8)(i)}`;
        G.chart(right.canvas,
          { x: [0, 12], y: [0, 1], xt: tenths(0, 12, 3), yt: [[0, "0"], [.5, "0.5"], [1, "1"]], at: D.times[t],
            series: all.filter(x => x !== a).map(x => ({ x: D.times, y: D.v[x][15], color: COL.dim })).concat([{ x: D.times, y: D.v[a][15],
              color: COL.cyan }]) });
        const total = 2 * D.v[a].reduce((s, v) => s + v[t], 0);
        right.read.innerHTML = `All 64 probabilities add up to <b>${total.toFixed(3)}</b>: two flips, at any time.`; };
      const time = G.slider(controls, "Time", D.times, 12, t => t.toFixed(1), draw);
      G.buttons(controls, "Attraction \u0394", [["0", 0], ["1", 1], ["2", 2], ["5", 5]], a, v => { a = v; draw(); }); G.player(controls, time, 6);
      G.pointer(left.canvas, () => spots, 12, i => { over = i; draw(); }); G.follow(right.canvas, time, D.times);
      notes.innerHTML = scale(RAMP.cyan, "0", "1, square-root scale") + legend([[COL.cyan, "selected \u0394"], [COL.dim, "the other three"]]); draw(); },
    time_crystal: () => {
      const left = G.figure(row, "Magnetization after every period", 190, 160),
        right = G.figure(row, "Magnetization of a spin in the middle, once per period", 230, 160);
      let error = "0.05", coupling = "0.3", over = null, spots = []; const periods = [...Array(11).keys()];
      const draw = () => { const t = time.index, i = over === null ? 14 : over, free = periods.map(n => Math.cos(Math.PI * (1 - error) * n)),
        c = D.v[`${error} ${coupling}`], v = coupling === "0" ? free : c[S.square(i).k], e = coupling === "0" ? free.map(() => 0)
          : D.e[`${error} ${coupling}`][S.square(i).k];
        spots = S.time_crystal(left.g, t / 10, { error, coupling });
        left.read.innerHTML = `<strong>${pm(v[t], e[t])}</strong>${place(6)(i)}, after ${t} period${t === 1 ? "" : "s"}`;
        G.chart(right.canvas,
          { x: [0, 10], y: [-1.1, 1.1], xt: tenths(0, 10, 2), yt: UNIT, cut: CUT, at: t,
            series: [{ x: periods, y: free, color: COL.dim, dash: 1 }, { x: periods, y: v, e, color: COL.cyan },
              { x: periods, y: v, e, color: COL.white, dots: 1 }] });
        right.read.innerHTML = e[t] <= CUT ? "" : `Here the estimated error is larger than ${CUT}.`; };
      const time = G.slider(controls, "Periods", periods, 4, String, draw);
      G.buttons(controls, "Error of the kick", [["5 %", "0.05"], ["10 %", "0.1"], ["15 %", "0.15"]], error, v => { error = v; draw(); });
      G.buttons(controls, "Coupling per period", [["0", "0"], ["0.1", "0.1"], ["0.3", "0.3"]], coupling, v => { coupling = v; draw(); });
      G.player(controls, time);
      G.pointer(left.canvas, () => spots, 16, i => { over = i; draw(); }); G.follow(right.canvas, time, periods);
      notes.innerHTML = SPIN + legend([[COL.cyan, "with this coupling"], [COL.dim, "without interactions", 1]]); draw(); },
    quantum_echo: () => {
      const left = G.figure(row, "Where a flip is noticed: 1 \u2212 OTOC", 190, 160),
        right = G.figure(row, "OTOC for the selected qubit, layer by layer", 230, 160);
      let marked = 7, over = null, spots = []; const L = [...Array(9).keys()];
      const draw = () => { const l = time.index, i = over === null ? marked : over,
        v = L.map(k => k ? D.v[k - 1][i] : 1); spots = S.quantum_echo(left.g, 0, { layers: l, marked: i });
        left.read.innerHTML = `<strong>${show(v[l])}</strong>OTOC for a flip of the qubit in row ${Math.floor(i / 5) + 1}, column ${i % 5 + 1}`;
        G.chart(right.canvas,
          { x: [0, 8], y: [-.4, 1.1], xt: tenths(0, 8, 2), yt: [[0, "0"], [.5, "0.5"], [1, "1"]], at: l,
            series: [{ x: L, y: v, color: COL.cyan }, { x: L, y: v, color: COL.white, dots: 1 }] });
        const seen = l ? D.v[l - 1].filter(x => x < .999).length : 0;
        right.read.innerHTML = `After ${l} layer${l === 1 ? "" : "s"}, the measured qubit notices a flip of <b>${seen} of 25</b> qubits.`; };
      const time = G.slider(controls, "Layers of the circuit", L, 5, String, draw); G.player(controls, time, 4);
      G.pointer(left.canvas, () => spots, 18, i => { over = i; draw(); }, i => { marked = i; draw(); });
      notes.innerHTML = scale(RAMP.cyan, "0, not noticed", "1") + legend([[COL.orange, "frame: measured qubit"]]); draw(); },
    worldlines: () => {
      const left = G.figure(row, "Where the quantum states are, gate by gate", 220, 160),
        right = G.figure(row, "OTOC, for a growing number of worldlines kept", 230, 160);
      let kept = null; const moments = [...Array(161).keys()].map(i => i / 8), last = D.kept.length - 1;
      const draw = () => { if (!kept) return; const n = kept.index, m = moments[time.index]; S.worldlines(left.g, 0, { moment: m, kept: n, gates: true });
        const layer = m < 10 ? `Forward, layer ${Math.floor(m) + 1}` : `Backward, layer ${20 - Math.floor(m)}`;
        left.read.innerHTML = `<strong>${m === 10 ? "Halfway" : m === 20 ? "Back at the start" : layer}</strong>`
          + `${D.kept[n]} quantum states and ${36 - D.kept[n]} random signs`;
        G.chart(right.canvas,
          { x: [3.5, D.kept[last] + .5], y: [-1, -.4], xt: [4, 6, 8, 10, 12].map(x => [x, String(x)]), yt: [[-1, "-1"], [-.8, "-0.8"], [-.6, "-0.6"], [-.4, "-0.4"]],
            series: [{ x: [3.5, D.kept[last] + .5], y: [D.all, D.all], color: COL.white, dash: 1 }, { x: D.kept, y: D.v, e: D.e, color: COL.cyan },
              { x: D.kept, y: D.v, color: COL.cyan, dots: 1 }, { x: [D.kept[n]], y: [D.v[n]], color: COL.white, dots: 1 }] });
        right.read.innerHTML = `<strong>${pm(D.v[n], D.e[n])}</strong>with ${D.kept[n]} of 36 worldlines`; };
      const time = G.slider(controls, "Layer", moments, 0, m => String(Math.round(m <= 10 ? m : 20 - m)), draw);
      kept = G.slider(controls, "Worldlines kept", D.kept, D.kept.indexOf(8), String, draw); G.player(controls, time, 12);
      notes.innerHTML = legend([[COL.orange, "ends on the measured qubit"], [COL.violet, "carries the flip"], [COL.cyan, "other worldlines that are kept"],
        [COL.white, "all 36 worldlines", 1]]) + "<span>+ and \u2212: random signs</span>"; draw(); },
    sensitivity_map: () => {
      const left = G.figure(row, "Change of the middle spin when one term of the Hamiltonian grows", 200, 200),
        right = G.figure(row, "The same over time, for the terms closest to the middle", 230, 160);
      let over = null, spots = [];
      const bond = (a, b) => D.bonds.findIndex(([x, y]) => x === a && y === b),
        lines = [["field on the middle spin", D.vf.map(v => v[24]), COL.cyan], ["bond to a neighbour", D.vb.map(v => v[bond(24, 25)]), COL.orange],
          ["field on a neighbour", D.vf.map(v => v[25]), COL.violet], ["the next bond", D.vb.map(v => v[bond(25, 26)]), COL.blue]];
      const draw = () => { const t = time.index, i = over === null ? 24 : over,
        site = i < 49; spots = S.sensitivity_map(left.g, t / (D.times.length - 1));
        const v = site ? D.vf[t][i] : D.vb[t][i - 49], e = site ? D.ef[t][i] : D.eb[t][i - 49];
        left.read.innerHTML = `<strong>${pm(v, e, 4)}</strong>`
          + `per unit of ${site ? "the field on the " + (i === 24 ? "middle spin" : place(7)(i)) : "the bond between " + D.bonds[i - 49].map(cell).join(" and ")}`;
        G.chart(right.canvas,
          { x: [0, .5], y: [-.5, .3], xt: tenths(0, .5, .1), yt: [[-.4, "-0.4"], [-.2, "-0.2"], [0, "0"], [.2, "0.2"]], left: 24, at: D.times[t],
            series: lines.map(([, y, color]) => ({ x: D.times, y, color })) });
        right.read.innerHTML = `The magnetization itself is <b>${pm(D.value[t], D.error[t])}</b> at this time.`; };
      const time = G.slider(controls, "Time", D.times, 4, t => t.toFixed(1), draw); G.player(controls, time, 3);
      G.pointer(left.canvas, () => spots, 12, i => { over = i; draw(); });
      notes.innerHTML = scale(UPDOWN, "\u22120.46", "+0.46") + legend(lines.map(([text, , color]) => [color, text]))
        + "<span>Small changes are drawn brighter than their share.</span>";
      draw(); },
    weak_plaquettes: () => {
      const left = G.figure(row, "Magnetization \u27e8Z\u27e9 of every spin (path tube)", 190, 160),
        right = G.figure(row, "Magnetization of a spin in the middle: path tube and windows", 230, 160);
      let weak = "0.1";
      const draw = () => { const t = time.index; S.weak_plaquettes(left.g, t / 80, { weak }); const P = D.points[weak], w = D.w[weak],
        until = (T, e) => T.filter((_, i) => e.slice(0, i + 1).every(x => x !== null && x <= CUT)).pop(),
          last = Math.max(until(D.times, D.e[weak][5]), P ? until(P.t, P.e) : 0), lastw = until(D.times, w.e);
        left.read.innerHTML = `<strong>${show(D.v[weak][5][t])}</strong>spin in row 3, column 3`
          + `${D.e[weak][5][t] > CUT ? ", <b>not accurate any more</b>" : ""}`;
        G.chart(right.canvas,
          { x: [0, 8], y: [-1, 1], xt: tenths(0, 8, 2), yt: UNIT, cut: CUT, at: D.times[t],
            series: [{ x: D.times, y: w.v, e: w.e, color: COL.orange }, { x: D.times, y: D.v[weak][5], e: D.e[weak][5], color: COL.cyan }].concat(P
              ? [{ x: P.t, y: P.v, e: P.e, color: COL.white, dots: 1 }] : []) });
        right.read.innerHTML = `Estimated error below ${CUT} until <b>t = ${last}</b> with the path tube, `
          + `until <b>t = ${lastw}</b> with windows of up to 25 sites.`;
        };
      const time = G.slider(controls, "Time", D.times, 20, t => t.toFixed(1), draw);
      G.buttons(controls, "Coupling between the plaquettes", [["0.1", "0.1"], ["0.3", "0.3"], ["1, uniform lattice", "1"]], weak,
        v => { weak = v; draw(); share(); });
      G.player(controls, time); G.follow(right.canvas, time, D.times);
      notes.innerHTML = SPIN + legend([[COL.cyan, "path tube"], [COL.orange, "windows"], [COL.white, "path tube, one calculation per point"]]);
      const more = G.el("div", { className: "row two more" }),
        f = G.figure(more, "Value at t = 4, added up over the n configurations that contribute most at t = 2 (n across)", 230, 130),
          text = G.el("div");
      more.append(text); box.append(more);
      const share = () => { const c = D.tube[weak],
        n = c.sums.map((_, i) => i);
        G.chart(f.canvas, { x: [0, 13], y: [-.5, 0], xt: [[0, "1"], [4, "16"], [8, "256"], [13, "8192"]],
          yt: [[-.4, "-0.4"], [-.2, "-0.2"], [0, "0"]], left: 24,
            series: [{ x: [0, 13], y: [c.sums[13], c.sums[13]], color: COL.white, dash: 1 }, { x: n, y: c.sums, color: COL.cyan }] });
        const few = `<strong>${Math.round(100 * c.sums[0] / c.sums[13])}%</strong>of what all 8,192 configurations carry comes from a single one. `
          + "Each plaquette has its own basis, which moves with the state, and in this basis one configuration describes the oscillation of all "
          + "plaquettes at once. A stronger coupling between the plaquettes spreads the value over more configurations.";
        const many = "<strong>Not converged</strong>On the uniform lattice 8,192 configurations are not enough. The path tube reports an estimated "
          + "error of about 1 for this value, so it must not be used.";
        text.innerHTML = `<div class="read">${weak === "1" ? many : few}</div>`;
        };
      draw(); share(); },
    growing_windows: () => {
      const left = G.figure(row, "The windows that contain the measured spin (white)", 230, 170),
        right = G.figure(row, "Magnetization of the measured spin over time", 230, 160);
      const lengths = [4, 6, 8, 10, 12, 14];
      const draw = () => { const n = length.value, t = time.index, W = D.windows[n],
        off = (v, i) => Math.abs(v[i] - D.exact[i]); S.growing_windows(left.g, 0, { length: n });
        left.read.innerHTML = `<strong>${n} \u2212 ${n - 1} = 1</strong>`
          + `${n} windows of ${n} sites are added and their ${n - 1} overlaps subtracted, so that everything near the spin counts once.`;
        G.chart(right.canvas,
          { x: [0, 4], y: [-1, 1], xt: tenths(0, 4, 1), yt: UNIT, at: D.times[t],
            series: [{ x: D.times, y: W.alone, color: COL.orange }, { x: D.times, y: W.together, color: COL.cyan },
              { x: D.times, y: D.exact, color: COL.white, dash: 1 }] });
        const text = x => x < 1e-6 ? "less than 0.000001" : x.toFixed(x < .001 ? 6 : 4);
        right.read.innerHTML = `Error at t = ${D.times[t].toFixed(1)}: <b>${text(off(W.together, t))}</b> for all windows together, `
          + `<b>${text(off(W.alone, t))}</b> for the one in the middle alone.`;
        };
      const length = G.slider(controls, "Sites of a window", lengths, 2, String, () => draw()),
        time = G.slider(controls, "Time", D.times, 20, t => t.toFixed(1), () => draw());
      G.follow(right.canvas, time, D.times);
      notes.innerHTML = legend([[COL.cyan, "added windows, and their combination"], ["#e0559a", "subtracted overlaps"],
        [COL.orange, "one window alone"], [COL.white, "windows of 20 sites, for comparison", 1]]);
      draw(); },
  };
  pages[name]();
})();
