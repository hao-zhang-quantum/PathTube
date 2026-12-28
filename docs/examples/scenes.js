/* The pictures of the example library: scenes[name](g, u, options) draws one moment, u = 0 ... 1, of the calculation in data/<name>.js. The
   overview plays all of them with one time; the page of an example draws the same picture larger. Every scene returns the positions of its sites. */
window.scenes = (function () {
  "use strict";
  const G = window.Gallery, { COL, RAMP, step, signed } = G, DATA = window.DATA = window.DATA || {};
  const frame = (list, u) => Math.min(list.length - 1, Math.round(u * (list.length - 1)));
  const grid = (g, rows, columns, share = .8) => { const p = Math.floor(Math.min(g.canvas.width / columns, g.canvas.height / rows) * (share + .12)),
    x0 = (g.canvas.width - p * (columns - 1)) / 2,
    y0 = (g.canvas.height - p * (rows - 1)) / 2, s = [];
    for (let r = 0; r < rows; r++) for (let c = 0; c < columns; c++) s.push([Math.round(x0 + c * p), Math.round(y0 + r * p)]); return { s, p }; };
  const odd = n => n - (n % 2 === 0 ? 1 : 0), size = p => Math.max(5, odd(Math.floor(p * .62)));
  const squareBonds = (rows, columns) => {
    const b = [];
    for (let r = 0; r < rows; r++) for (let c = 0; c < columns; c++) {
      const i = r * columns + c; if (c + 1 < columns) b.push([i, i + 1]); if (r + 1 < rows) b.push([i, i + columns]);
    } return b;
  };

  // Sites that a symmetry relates to one that was computed: its number, and the sign of a Neel state there
  const square = i => {
    let r = Math.floor(i / 6), c = i % 6; const parity = r + c; r = Math.min(r, 5 - r); c = Math.min(c, 5 - c); if (r > c) [r, c] = [c, r];
    return { k: [0, 1, 2, , 3, 4, , , 5][r * 3 + c], sign: (parity + r + c) % 2 ? -1 : 1 };
  };
  const skew = i => {
    let r = Math.floor(i / 6), c = i % 6; if (r > c) [r, c] = [c, r]; if (c > 5 - r) [r, c] = [5 - c, 5 - r]; return [0, 6, 10][r] + c - r;
  };

  const list = {};
  list.ising_quench = (g, u, { field = 3 } = {}) => {
    const D = DATA.ising_quench, t = frame(D.times, u), { s, p } = grid(g, 6, 6); G.clear(g);
    squareBonds(6, 6).forEach(([a, b]) => G.line(g, ...s[a], ...s[b], COL.bond));
    s.forEach((q, i) => G.spin(g, ...q, size(p), D.v[field][square(i).k][t], D.e[field][square(i).k][t])); return s;
  };
  list.triangular_lattice = (g, u, { diagonal = 1, bend = Math.min(1, diagonal) } = {}) => {
    const D = DATA.triangular_lattice, t = frame(D.times, u), p = Math.floor(Math.min(g.canvas.width / (6 + 2.5 * bend), g.canvas.height / 6.2)),
      s = [];
    for (let r = 0; r < 6; r++) for (let c = 0; c < 6; c++) s.push([Math.round(g.canvas.width / 2 + p * (c - 2.5 - bend * (r - 2.5) / 2)),
      Math.round(g.canvas.height / 2 + p * (r - 2.5) * (1 - .1 * bend))]);
    G.clear(g);
    if (diagonal > 0) for (let r = 0; r < 5; r++) for (let c = 0; c < 5; c++) G.line(g, ...s[r * 6 + c], ...s[r * 6 + c + 7],
      step("violet", .25 + .4 * Math.min(1, diagonal)));
    squareBonds(6, 6).forEach(([a, b]) => G.line(g, ...s[a], ...s[b], COL.bond));
    s.forEach((q, i) => G.spin(g, ...q, size(p), D.v[diagonal][skew(i)][t], D.e[diagonal][skew(i)][t])); return s;
  };
  /* The points (x, y), y upwards or downwards, as positions in the canvas with a margin, and the distance of neighbours. */
  const fit = (g, sites, margin = 9, up = false) => {
    const W = g.canvas.width, H = g.canvas.height, X = sites.map(q => q[0]), Y = sites.map(q => up ? -q[1] : q[1]);
    const [x0, x1, y0, y1] = [Math.min(...X), Math.max(...X), Math.min(...Y), Math.max(...Y)];
    const p = Math.min((W - 2 * margin) / (x1 - x0), (H - 2 * margin) / (y1 - y0));
    return { p, s: sites.map((_, i) => [Math.round(W / 2 + p * (X[i] - (x0 + x1) / 2)), Math.round(H / 2 + p * (Y[i] - (y0 + y1) / 2))]) };
  };
  const THIRD = ["cyan", "up", "violet"];
  list.kagome_quench = (g, u, { lattice = "kagome" } = {}) => {                              // arrows at 120 degrees, as long as the order is strong
    const D = DATA.kagome_quench[lattice], t = frame(D.times, u), v = D.v[t], known = D.e[t] !== null && D.e[t] <= .1;
    const { s, p } = fit(g, D.sites, 11, true);
    G.clear(g); D.bonds.forEach(([a, b]) => G.line(g, ...s[a], ...s[b], COL.bond));
    s.forEach(([x, y], i) => {
      const angle = 2 * Math.PI / 3 * D.thirds[i], long = p * .44 * Math.max(0, v), [dx, dy] = [Math.sin(angle) * long, -Math.cos(angle) * long];
      g.fillStyle = COL.bg; g.fillRect(x - 2, y - 2, 5, 5); g.fillStyle = known ? COL.axis : COL.dim; g.fillRect(x - 1, y - 1, 3, 3);
      if (!known || long < 1) return;
      const color = step(THIRD[D.thirds[i]], .55 + .3 * v);
      G.line(g, x - dx, y - dy, x + dx, y + dy, color, 2); g.fillRect(Math.round(x + dx) - 1, Math.round(y + dy) - 1, 4, 4);
    }); return s;
  };
  list.kicked_ising_127 = (g, u, { steps = 5, marked = null } = {}) => {
    const D = DATA.kicked_ising_127, k = frame(D.degrees, u), { s, p } = fit(g, D.sites); G.clear(g);
    D.bonds.forEach(([a, b]) => G.line(g, ...s[a], ...s[b], COL.bond));
    s.forEach((q, i) => G.tile(g, ...q, odd(Math.floor(p * .8)), signed(D.v[steps - 1][k][i]), i === marked ? COL.white : COL.bg)); return s;
  };
  const BOND = { x: "#5fe6f0", y: "#b9a2ff", z: "#ffb347" };
  list.kitaev_honeycomb = (g, u, { couplings = "1 1 1", marked = null } = {}) => {
    const D = DATA.kitaev_honeycomb, t = frame(D.times, u), { s } = fit(g, D.sites, 6), bonds = [];
    for (const kind of "xyz") D.bonds[kind].forEach(([a, b], k) => bonds.push({ a, b, kind, k }));
    const middle = bonds.map(b => [(s[b.a][0] + s[b.b][0]) / 2, (s[b.a][1] + s[b.b][1]) / 2]);
    const far = ([x, y]) => Math.hypot(x - g.canvas.width / 2, y - g.canvas.height / 2);
    G.clear(g);
    bonds.forEach((b, i) => {
      const v = Math.abs(D.v[couplings][b.kind][b.k][t]), e = D.e[couplings][b.kind][b.k][t];
      G.line(g, ...s[b.a], ...s[b.b], marked === i ? COL.white : COL.grid, marked === i ? 9 : 7);
      if (e === null || e > .1) return;                                                 // not accurate enough to show
      if (v > .02) G.line(g, ...s[b.a], ...s[b.b], BOND[b.kind], v > .7 ? 5 : v > .4 ? 4 : v > .2 ? 3 : v > .08 ? 2 : 1);
    });
    s.forEach(q => G.tile(g, ...q, 5, COL.text));
    middle.bonds = bonds; middle.central = middle.reduce((best, q, i) => far(q) < far(middle[best]) ? i : best, 0); return middle;
  };
  const decades = v => Math.max(0, 1 + Math.log10(Math.max(1e-9, Math.abs(v))) / 3);      // 0.001 -> 0, 1 -> 1
  list.long_range_ions = (g, u, { power = 3 } = {}) => {
    const D = DATA.long_range_ions, t = frame(D.times, u), W = g.canvas.width, H = g.canvas.height, cell = Math.floor((W - 12) / 17),
      x0 = Math.round((W - cell * 17) / 2), top = 26, n = Math.floor((H - top - 6) / 2);
    G.clear(g);
    for (let k = 0; k < n; k++) {
      const i = Math.round(k / (n - 1) * (D.times.length - 1));
      for (let q = 0; q < 17; q++) {
        const d = Math.abs(q - 8), v = d ? D.v[power][d - 1][i] : 1; g.fillStyle = step("violet", decades(v)); if (i > t) g.fillStyle = "#0b0c22";
        g.fillRect(x0 + q * cell, H - 6 - 2 * k - 2, cell - 1, 2);
      }
    }
    const s = [];
    for (let q = 0; q < 17; q++) {
      const d = Math.abs(q - 8), v = d ? D.v[power][d - 1][t] : 1; s.push([x0 + q * cell + (cell >> 1), 13]);
      G.tile(g, ...s[q], Math.max(5, odd(cell - 3)), step("violet", decades(v)), q === 8 ? COL.white : COL.dim);
    } return s;
  };
  const causalCone = (edges, marked, layers) => {                                       // every layer brings in the neighbours of the qubits so far
    const nodes = new Set(edges[marked]), inside = new Set([marked]);
    for (let k = 0; k < layers; k++) {
      const before = new Set(nodes);
      edges.forEach(([a, b], i) => { if (before.has(a) || before.has(b)) { nodes.add(a); nodes.add(b); inside.add(i); } });
    }
    return { nodes, edges: inside };
  };
  list.causalCone = causalCone;
  list.maxcut_qaoa = (g, u, { layers = u < .34 ? 0 : u < .67 ? 1 : 2, marked = null } = {}) => {
    const D = DATA.maxcut_qaoa, W = g.canvas.width, H = g.canvas.height,
      s = D.nodes.map(([x, y]) => [Math.round(8 + x * (W - 16)), Math.round(8 + y * (H - 16))]);
    G.clear(g);
    const cone = marked === null || !layers ? null : causalCone(D.edges, marked, layers), value = i => layers ? D.v[layers - 1][i] : .5;
    D.edges.forEach(([a, b], i) => {
      const inside = cone && cone.edges.has(i);
      G.line(g, ...s[a], ...s[b], i === marked ? COL.white : cone ? (inside ? COL.cyan : COL.grid) : step("up", .2 + (value(i) - .5) * 2.4),
        i === marked || inside ? 2 : 1);
    });
    s.forEach((q, i) => G.tile(g, ...q, 5, cone ? (cone.nodes.has(i) ? COL.white : COL.dim) : COL.text));
    const middle = D.edges.map(([a, b]) => [(s[a][0] + s[b][0]) / 2, (s[a][1] + s[b][1]) / 2]); return middle;
  };
  list.two_magnons = (g, u, { attraction = 1 } = {}) => {
    const D = DATA.two_magnons, t = frame(D.times, u), { s, p } = grid(g, 8, 8, .88); G.clear(g);
    squareBonds(8, 8).forEach(([a, b]) => G.line(g, ...s[a], ...s[b], COL.grid));
    s.forEach((q, i) => {
      const c = i % 8; G.tile(g, ...q, odd(Math.floor(p * .8)), step("cyan", Math.sqrt(D.v[attraction][(i >> 3) * 4 + Math.min(c, 7 - c)][t])));
    });
    return s;
  };
  list.time_crystal = (g, u, { error = "0.05", coupling = "0.3" } = {}) => {
    const D = DATA.time_crystal, t = Math.min(10, Math.round(u * 10)), { s, p } = grid(g, 6, 6), free = Math.cos(Math.PI * (1 - error) * t);
    G.clear(g); squareBonds(6, 6).forEach(([a, b]) => G.line(g, ...s[a], ...s[b], coupling === "0" ? COL.grid : COL.bond));
    s.forEach((q, i) => G.spin(g, ...q, size(p),
      ...(coupling === "0" ? [free] : [D.v[`${error} ${coupling}`][square(i).k][t], D.e[`${error} ${coupling}`][square(i).k][t]])));
    return s;
  };
  list.quantum_echo = (g, u, { layers = Math.round(u * 8), marked = null } = {}) => {
    const D = DATA.quantum_echo, { s, p } = grid(g, 5, 5); G.clear(g); squareBonds(5, 5).forEach(([a, b]) => G.line(g, ...s[a], ...s[b], COL.grid));
    s.forEach((q, i) => G.tile(g, ...q, odd(Math.floor(p * .74)), step("cyan", layers ? Math.min(1, 1 - D.v[layers - 1][i]) : 0), i === 12
      ? COL.orange : i === marked ? COL.white : COL.dim));
    return s;
  };
  const SIGNS = [...Array(720)].map((_, i) => { const x = Math.sin(i * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x) < .5 ? -1 : 1; });
  /* A gate in its box: { kind, part: how far a swap has come, down: along a column }. */
  function piece(g, x, y, { kind, part = 0, down }) {
    g.fillStyle = COL.dim; g.fillRect(x - 24, y - 19, 48, 38); g.fillStyle = COL.bg; g.fillRect(x - 23, y - 18, 46, 36);
    const cell = (X, Y, color, letter) => { g.fillStyle = COL.bg; g.fillRect(X - 7, Y - 7, 15, 15); G.tile(g, X, Y, 13, color);
      G.tiny(g, letter, X, Y - 2, COL.bg, .5); };
    if (kind === "ROTATE") [..."XYZ"].forEach((c, i) => cell(x + 15 * (i - 1), y, COL.cyan, c));
    else if (kind === "SWAP+ZZ") [[1, COL.dim], [-1, COL.cyan]].forEach(([side, color]) => {
      const shift = side * Math.round(8 * (1 - 2 * part)); cell(x + (down ? 0 : shift), y + (down ? shift : 0), color, ""); });
    else cell(x, y, kind === "FLIP" ? COL.violet : COL.orange, kind === "FLIP" ? "X" : "Z");
  }
  /* The gate at a moment between 0 and 20, and the one after it. On the way back the gates come in the opposite order. */
  const gate = (k, f) => {
    const back = k > 9, layer = back ? 19 - k : k, rotate = { kind: "ROTATE", layer }, swap = { kind: "SWAP+ZZ", layer, down: layer % 2, part: f };
    return back ? (f < 1 ? [swap, rotate] : [rotate, k < 19 ? { ...swap, down: (layer + 1) % 2, part: 0 } : { kind: "MEASURE" }])
      : (f > 0 ? [swap, k < 9 ? rotate : { kind: "FLIP" }] : [rotate, swap]);
  };
  list.worldlines = (g, u, { moment = u * 20, kept = 3, gates = false } = {}) => {
    const D = DATA.worldlines, { s, p } = grid(gates ? { canvas: { width: 160, height: 160 } } : g, 6, 6), k = Math.min(19, Math.floor(moment)),
      f = Math.min(1, Math.max(0, (moment - k) * 2 - .5)), layer = k < 10 ? k : 19 - k, lines = D.lines[kept], d = odd(Math.floor(p * .62));
    const [now, next] = moment === 10 ? [{ kind: "FLIP" }, gate(10, 0)[0]] : moment === 20 ? [{ kind: "MEASURE" }, gate(0, 0)[0]] : gate(k, f);
    G.clear(g);
    squareBonds(6, 6).forEach(([a, b]) => G.line(g, ...s[a], ...s[b], COL.grid));
    const at = i => { const [a, b] = [s[D.paths[i][k]], s[D.paths[i][k + 1]]]; return [a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])]; };
    const all = s.map((_, i) => at(i));
    all.forEach(([x, y], i) => { if (lines.includes(i)) return; g.fillStyle = COL.dim; const X = Math.round(x), Y = Math.round(y);
      g.fillStyle = COL.bg; g.fillRect(X - 4, Y - 4, 9, 9); g.fillStyle = COL.dim; g.fillRect(X - 2, Y, 5, 1);
      if (SIGNS[i * 10 + layer] > 0) g.fillRect(X, Y - 2, 1, 5); });
    [...lines].reverse().forEach(i => {
      const [x, y] = all[i].map(Math.round), color = i === D.order[0] ? COL.orange : i === D.order[1] ? COL.violet : COL.cyan, r = (d >> 1) + 3;
      const letter = now.kind === "ROTATE" ? D.turns[layer][D.paths[i][k + (k > 9)]] : now.kind === "FLIP" && i === D.order[1] ? "X"
        : now.kind === "MEASURE" && i === D.order[0] ? "Z" : "";
      if (gates && letter && now.layer === undefined) { g.fillStyle = COL.white; g.fillRect(x - r, y - r, 2 * r + 1, 2 * r + 1); }
      G.tile(g, x, y, d, color); if (gates) G.tiny(g, letter, x, y - 2, COL.bg, .5); });
    if (gates) [["NOW", now, 14], ["NEXT", next, 88]].forEach(([title, which, y]) => {
      G.tiny(g, title, 190, y, COL.white, .5); piece(g, 190, y + 28, which); G.tiny(g, which.kind, 190, y + 51, y < 50 ? COL.cyan : COL.dim, .5); });
    return all;
  };
  const faint = v => Math.sign(v) * Math.pow(Math.abs(v) / .46, .4);                        // small changes stay visible
  list.sensitivity_map = (g, u) => {
    const D = DATA.sensitivity_map, t = frame(D.times, u), { s, p } = grid(g, 7, 7, .84), d = odd(Math.floor(p * .5)); G.clear(g);
    D.bonds.forEach(([a, b], i) => { const v = faint(D.vb[t][i]); G.line(g, ...s[a], ...s[b], Math.abs(v) < .1 ? COL.grid : signed(v), 5); });
    s.forEach((q, i) => G.tile(g, ...q, d, signed(faint(D.vf[t][i])), i === 24 ? COL.white : COL.bg));
    const all = s.concat(D.bonds.map(([a, b]) => [(s[a][0] + s[b][0]) / 2, (s[a][1] + s[b][1]) / 2])); return all;
  };
  list.weak_plaquettes = (g, u, { weak = "0.1" } = {}) => {
    const D = DATA.weak_plaquettes, t = frame(D.times, u), { s, p } = grid(g, 6, 6); G.clear(g);
    squareBonds(6, 6).forEach(([a, b]) => {
      const inside = (a % 6 >> 1) === (b % 6 >> 1) && (Math.floor(a / 6) >> 1) === (Math.floor(b / 6) >> 1);
      G.line(g, ...s[a], ...s[b], inside ? COL.cyan : weak === "1" ? COL.cyan : weak === "0.3" ? "#0b5f7c" : COL.grid, inside ? 3 : weak === "1" ? 3
        : 1);
    });
    s.forEach((q, i) => { const { k, sign } = square(i); G.spin(g, ...q, size(p), sign * D.v[weak][k][t], D.e[weak][k][t]); }); return s;
  };
  list.growing_windows = (g, u, { length = 4 + 2 * Math.min(4, Math.floor(u * 5)) } = {}) => {
    const W = g.canvas.width, H = g.canvas.height, from = 6, to = 34, cell = W / (to - from), X = i => (i - from) * cell, y0 = 12,
      bars = 2 * length - 1, h = Math.max(2, Math.min(6, Math.floor((H - 34) / bars) - 1));
    G.clear(g);
    g.fillStyle = "#15173a"; g.fillRect(Math.round(X(20)), 22, Math.ceil(cell), H - 26); let y = 24;
    for (let i = from; i < to; i++) {
      const near = Math.abs(i - 20) < length;
      G.tile(g, X(i) + cell / 2, y0, Math.max(3, odd(Math.floor(cell - 2))), i === 20 ? COL.white : near ? (i % 2 ? COL.blue : COL.orange)
        : COL.bond);
    }
    for (let k = 0; k < length; k++) {
      g.fillStyle = COL.cyan; g.fillRect(Math.round(X(20 - length + 1 + k)), y, Math.round(cell * length) - 1, h); y += h + 1;
    }
    for (let k = 0; k < length - 1; k++) {
      g.fillStyle = "#e0559a"; g.fillRect(Math.round(X(20 - length + 2 + k)), y, Math.round(cell * (length - 1)) - 1, h); y += h + 1;
    } return [];
  };
  list.playground = (g, u) => {                                                           // a lattice that is being drawn
    const { s, p } = grid(g, 3, 4), bonds = squareBonds(3, 4).concat([[0, 5], [5, 10], [1, 6], [6, 11]]), n = u * bonds.length, k = Math.floor(n);
    G.clear(g);
    bonds.slice(0, k).forEach(([a, b]) => G.line(g, ...s[a], ...s[b], COL.axis, 2));
    if (k < bonds.length) {
      const [a, b] = bonds[k], f = n - k, x = s[a][0] + f * (s[b][0] - s[a][0]), y = s[a][1] + f * (s[b][1] - s[a][1]);
      G.line(g, ...s[a], x, y, COL.cyan, 2);
    }
    s.forEach((q, i) => G.spin(g, ...q, size(p), i % 2 ? -1 : 1)); return s;
  };
  list.square = square; list.BOND = BOND; return list;
})();
