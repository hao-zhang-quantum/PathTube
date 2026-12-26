/* The six levels of the tutorial page. Data: tutorial_data.js (made by make_data.py); level 4 runs live with engine.js. */
(async function () {
  "use strict";
  const T = window.TUTORIAL, P = window.PTEngine, $ = id => document.getElementById(id), S = 126;
  const COL = { bg: "#080a1c", grid: "#1b1e48", axis: "#6a5fd0", text: "#d6daf2", cyan: "#5fe6f0", orange: "#ffb347", violet: "#b9a2ff", blue: "#6db3ff", dim: "#5a5fb8", white: "#ffffff" };
  const RAMP = {                                                       // five steps from dark to bright
    fwd: ["#080a1c", "#2b1a12", "#6b3d10", "#c97a1e", "#ffb347", "#fff2c8"], bwd: ["#080a1c", "#101f45", "#1c4384", "#3478c8", "#6db3ff", "#e0f0ff"],
    con: ["#080a1c", "#1d1646", "#44348c", "#7e63d6", "#b9a2ff", "#ffffff"], cy: ["#080a1c", "#06314a", "#0b5f7c", "#1595a8", "#5fe6f0", "#ffffff"] };
  const rgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
  const BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];
  const fmt = n => Math.round(n).toLocaleString("en-US");
  async function unpack(b64) { const bin = atob(b64), a = new Uint8Array(bin.length); for (let i = 0; i < a.length; i++) a[i] = bin.charCodeAt(i); return new Uint8Array(await new Response(new Blob([a]).stream().pipeThrough(new DecompressionStream("deflate"))).arrayBuffer()); }
  const el = (tag, attrs, html) => { const e = document.createElement(tag); Object.assign(e, attrs || {}); if (html !== undefined) e.innerHTML = html; return e; };
  function figure(parent, title, w, h, cls) { const f = el("figure"), c = el("canvas", { width: w, height: h }), r = el("div", { className: "read" }); f.append(el("figcaption", { className: cls || "" }, title), c, r); parent.append(f); return { c, r }; }
  function segment(id, items, first, on) { const box = $(id), bs = items.map(([label, val]) => { const b = el("button", { type: "button" }, label); b.onclick = () => { bs.forEach(x => x.setAttribute("aria-pressed", x === b)); on(val); }; b.setAttribute("aria-pressed", val === first); box.append(b); return b; }); }

  // ---------------------------------------------------------------- quests, kept in the browser
  let done = {}; try { done = JSON.parse(localStorage.getItem("pathtube-tutorial")) || {}; } catch (e) { /* storage not available */ }
  const names = ["The path tube", "Evolution kernel", "Tracking engine", "Averaging engine", "Random signs", "65 qubits"];
  names.forEach((n, i) => $("map").append(el("li", {}, `<a href="#l${i + 1}" id="m${i + 1}"><span class="node">${i + 1}</span><span>${n}</span></a>`)));
  const paint = i => { $("q" + i).classList.toggle("done", !!done[i]); $("m" + i).classList.toggle("done", !!done[i]); $("m" + i).firstChild.textContent = done[i] ? "★" : i; };
  function win(i, text) { const q = $("q" + i).querySelector("span"); if (text) q.innerHTML = text; if (!done[i]) { done[i] = 1; try { localStorage.setItem("pathtube-tutorial", JSON.stringify(done)); } catch (e) { /* storage not available */ } } paint(i); }
  for (let i = 1; i <= 6; i++) paint(i);

  // ---------------------------------------------------------------- pixel lettering and stars
  const FONT = { A: "01110100011000111111100011000110001", B: "11110100011000111110100011000111110", C: "01110100011000010000100001000101110", D: "11110100011000110001100011000111110", E: "11111100001000011110100001000011111", F: "11111100001000011110100001000010000", G: "01110100011000010111100011000101110", H: "10001100011000111111100011000110001", I: "11111001000010000100001000010011111", K: "10001100101010011000101001001010001", L: "10000100001000010000100001000011111", M: "10001110111010110101100011000110001", N: "10001110011010110011100011000110001", O: "01110100011000110001100011000101110", P: "11110100011000111110100001000010000", Q: "01110100011000110001101011001001101", R: "11110100011000111110101001001010001", S: "01111100001000001110000010000111110", T: "11111001000010000100001000010000100", U: "10001100011000110001100011000101110", V: "10001100011000110001100010101000100", Y: "10001100010101000100001000010000100", 5: "11111100001111000001000011000101110", 6: "01110100001000011110100011000101110" };
  document.querySelectorAll("h2").forEach(h => {
    const s = h.textContent, c = el("canvas", { width: s.length * 6 + 1, height: 9 }), g = c.getContext("2d"), grad = ["#ffffff", "#d4fbff", "#9af2f8", "#5fe6f0", "#4fb6ee", "#6b8ff0", "#8f6fe8"];
    [["#3b1c78", 1], [null, 0]].forEach(([shadow, d]) => [...s].forEach((ch, i) => { const f = FONT[ch]; if (f) for (let k = 0; k < 35; k++) if (f[k] === "1") { g.fillStyle = shadow || grad[(k / 5) | 0]; g.fillRect(i * 6 + k % 5 + d, ((k / 5) | 0) + d, 1, 1); } }));
    c.setAttribute("aria-hidden", "true"); h.innerHTML = `<span class="lv">${h.dataset.lv}</span><span class="sr">${s}</span>`; h.append(c);
  });
  (function stars() { const c = $("stars"), g = c.getContext("2d"), r = P.rng(4); c.width = 480; c.height = 300; for (let i = 0; i < 260; i++) { g.fillStyle = ["#1b2348", "#26325c", "#3a4a7a", "#5f74a8"][(r() * 4) | 0]; g.fillRect((r() * 480) | 0, (r() * 300) | 0, 1, 1); } })();

  // ---------------------------------------------------------------- pictures: maps of configurations, line charts, scatter plots
  function drawMap(c, amp, ramp, keep) {                               // amp 0..255 over five decades of amplitude; keep(i) false = black
    const g = c.getContext("2d"), im = g.createImageData(S, S), R = RAMP[ramp].map(rgb), n = R.length - 1;
    for (let i = 0; i < S * S; i++) { const x = i % S, y = (i / S) | 0, on = !keep || keep(i), v = on ? Math.pow(amp[i] / 255, 1.6) * n * .999 : 0, k = Math.min(n, Math.floor(v + BAYER[(y % 4) * 4 + x % 4] / 16)), q = on ? R[Math.max(k, keep ? 1 : 0)] : [5, 6, 15]; im.data.set([q[0], q[1], q[2], 255], 4 * i); }
    g.putImageData(im, 0, 0);
  }
  const TINY = { 0: "111101101101111", 1: "010110010010111", 2: "111001111100111", 3: "111001111001111", 4: "101101111001001", 5: "111100111001111", 6: "111100111101111", 7: "111001001001001", 8: "111101111101111", 9: "111101111001111", ".": "000000000000010", "-": "000000111000000", "/": "001001010100100", J: "001001001101111", k: "100101110101101" };
  function tiny(g, s, x, y, col, align) { s = String(s); if (align) x -= Math.round((s.length * 4 - 1) * align); g.fillStyle = col; [...s].forEach((ch, i) => { const f = TINY[ch]; if (f) for (let k = 0; k < 15; k++) if (f[k] === "1") g.fillRect(Math.round(x) + i * 4 + k % 3, Math.round(y) + ((k / 3) | 0), 1, 1); }); }
  function axes(c, x0, x1, y0, y1, xt, yt, o) {
    const g = c.getContext("2d"), L = o && o.left || 22, B = 12, w = c.width - L - 5, h = c.height - B - 5, X = v => L + (v - x0) / (x1 - x0) * w, Y = v => 5 + (y1 - v) / (y1 - y0) * h;
    g.fillStyle = COL.bg; g.fillRect(0, 0, c.width, c.height);
    for (const [v, s] of yt) { g.fillStyle = COL.grid; g.fillRect(L, Math.round(Y(v)), w, 1); tiny(g, s, L - 3, Y(v) - 2, COL.text, 1); }
    for (const [v, s] of xt) { g.fillStyle = COL.grid; g.fillRect(Math.round(X(v)), 5, 1, h); tiny(g, s, X(v), 5 + h + 4, COL.text, v === x0 && x0 < 0 ? 0 : v === x1 ? 1 : .5); }
    g.strokeStyle = COL.axis; g.strokeRect(L + .5, 5.5, w, h); return { g, X, Y };
  }
  function line(a, xs, ys, col, dash) { let p = null; a.g.fillStyle = col; xs.forEach((x, i) => { const q = [a.X(x), a.Y(ys[i])]; if (p) { const n = Math.max(1, Math.ceil(Math.max(Math.abs(q[0] - p[0]), Math.abs(q[1] - p[1])))); for (let k = 0; k <= n; k++) { const u = Math.round(p[0] + (q[0] - p[0]) * k / n), v = Math.round(p[1] + (q[1] - p[1]) * k / n); if (!dash || u % 5 < 3) a.g.fillRect(u, v, 1, dash ? 1 : 2); } } p = q; }); }
  const corr = (x, y) => { const m = a => a.reduce((s, v) => s + v, 0) / a.length, mx = m(x), my = m(y); let a = 0, b = 0, c = 0; x.forEach((v, i) => { a += (v - mx) * (y[i] - my); b += (v - mx) ** 2; c += (y[i] - my) ** 2; }); return b && c ? a / Math.sqrt(b * c) : NaN; };
  function scatter(c, x, y, lo, hi, ticks, col, diagonal) { const a = axes(c, lo, hi, lo, hi, ticks, ticks, { left: 26 }); if (diagonal) line(a, [lo, hi], [lo, hi], COL.dim, true); a.g.fillStyle = col; x.forEach((v, i) => a.g.fillRect(Math.round(a.X(Math.min(hi, Math.max(lo, v)))) - 1, Math.round(a.Y(Math.min(hi, Math.max(lo, y[i])))) - 1, 3, 3)); }

  // ---------------------------------------------------------------- level 1
  const tube = T.tube, KS = tube.K, maps = await Promise.all(tube.maps.map(r => Promise.all(r.map(async m => ({ rank: await unpack(m[0]), amp: await unpack(m[1]) })))));
  const tf = [["Forward |ψ|", "fwd"], ["Backward |χ|", "bwd"], ["Contribution |c|", "con"]].map(([t, k]) => ({ k, ...figure($("tube"), t, S, S, k) }));
  $("tube-k").max = KS.length - 1; $("tube-k").value = KS.length - 1;
  function drawTube() {
    const t = +$("tube-t").value, k = +$("tube-k").value; $("tube-t-o").textContent = (t * .2).toFixed(1) + "/J"; $("tube-k-o").textContent = fmt(KS[k]) + " of 15,876";
    tf.forEach((f, i) => { const m = maps[t][i], v = tube.sum[t][i][k]; drawMap(f.c, m.amp, f.k, a => m.rank[a] <= k); f.r.innerHTML = i < 2 ? `<strong>${(100 * v).toFixed(1)}%</strong>of the ${i ? "backward" : "forward"} state` : `<strong>${v.toFixed(3)}</strong>measured value, exact ${tube.value.toFixed(3)}`; });
    const err = Math.abs(tube.sum[t][2][k] - tube.value), share = tube.sum[t][0][k]; if (t === 4 && err < .01 && KS[k] <= 512) win(1, `Done. ${KS[k]} configurations give the measured value within 0.01, although they hold only ${(100 * share).toFixed(0)}% of the forward state. To hold 99% of it takes about 9,700.`);
  }
  $("tube-t").oninput = $("tube-k").oninput = drawTube; drawTube();

  // ---------------------------------------------------------------- level 2
  const kern = {}; for (const u of ["0", "4", "8"]) { kern[u] = {}; for (const f of ["sites", "frame"]) kern[u][f] = { k90: T.kernel[u][f].k90, maps: await Promise.all(T.kernel[u][f].maps.map(unpack)) }; }
  const kf = [["Fixed sites", "sites", "fwd"], ["Moving frame", "frame", "cy"]].map(([t, k, r]) => ({ k, ramp: r, ...figure($("kern"), t, S, S, r) })); let kernU = "4";
  function drawKernel() {
    const t = +$("kern-t").value, i = Math.round(t / 10); $("kern-t-o").textContent = (t * .02).toFixed(2) + "/J";
    kf.forEach(f => { drawMap(f.c, kern[kernU][f.k].maps[i], f.ramp); const n = kern[kernU][f.k].k90[t]; f.r.innerHTML = `<strong>${fmt(n)}</strong>configuration${n === 1 ? " holds" : "s hold"} 90% of the state`; });
    if (kernU === "0" && Math.abs(t - 30) <= 2) win(2, `Done. Without interaction ${fmt(kern[0].sites.k90[t])} configurations on fixed sites become one in the moving frame.`);
  }
  $("kern-t").step = 1; $("kern-t").oninput = drawKernel; segment("kern-u", [["off", "0"], ["U = 4J", "4"], ["U = 8J", "8"]], "4", u => { kernU = u; drawKernel(); }); drawKernel();

  const LY = T.echo.layout, NW = 18, hue = i => ["#5fe6f0", "#ffb347", "#b9a2ff", "#6db3ff", "#ffd27a", "#19c8d8", "#e58bff", "#8df0a8", "#ff8f70"][i % 9]; let frac = 0, target = 0, raf = 0;
  function drawLines() {
    const c = $("wl"), g = c.getContext("2d"), X = t => 8 + t * (c.width - 16) / LY.moments, Y = r => 8 + r * 10, row = LY.holds.map(h => { const r = []; h.forEach((w, q) => { r[w] = q; }); return r; });
    const y = (w, t) => Y(row[t][w] * (1 - frac) + w * frac); g.fillStyle = COL.bg; g.fillRect(0, 0, c.width, c.height);
    for (let w = 0; w < NW; w++) { g.fillStyle = hue(w); for (let t = 0; t < LY.moments; t++) { const a = X(t), b = X(t + 1), ya = y(w, t), yb = y(w, t + 1); for (let x = Math.round(a); x <= Math.round(b); x++) { const s = Math.min(1, Math.max(0, ((x - a) / (b - a) - .2) / .6)), v = Math.round(ya + (yb - ya) * s), z = Math.round(ya + (yb - ya) * Math.min(1, s + 1.7 / (b - a))); g.fillRect(x, Math.min(v, z), 1, Math.abs(z - v) + 2); } } }
    g.fillStyle = COL.white; for (const [t, a, b] of LY.gates) { const x = Math.round(X(t + .1)), p = y(a, t), q = y(b, t); g.fillRect(x, Math.round(Math.min(p, q)), 1, Math.round(Math.abs(p - q)) + 2); for (const v of [p, q]) g.fillRect(x - 1, Math.round(v) - 1, 3, 4); }
  }
  function tick() { const still = matchMedia("(prefers-reduced-motion: reduce)").matches; frac += Math.sign(target - frac) * Math.min(Math.abs(target - frac), still ? 1 : .05); drawLines(); raf = frac === target ? 0 : requestAnimationFrame(tick); }
  function wlMode(m) { target = m; $("wl-cap").textContent = m ? "Each row follows one stored state: every worldline is straight" : "Each row is one qubit of the processor: SWAPs carry the states from row to row"; if (!raf) raf = requestAnimationFrame(tick); }
  segment("wl-mode", [["Fixed qubits", 0], ["Moving frame", 1]], 0, wlMode); wlMode(0); drawLines();

  // ---------------------------------------------------------------- level 3
  const tr = T.track, BM = tr.m.filter(m => m >= 10), time = tube.exact.map((_, i) => i * .02), sets = {}; let mode = "sites"; $("trk-k").max = BM.length - 1;
  for (const f of ["sites", "frame", "two"]) for (const m of BM) if (tr.runs[f][m]) sets[f + m] = await unpack(tr.runs[f][m].sets);
  function drawTrack() {
    const m = BM[+$("trk-k").value], full = m > 15000, run = tr.runs[mode][m] || tr.runs.frame[m], a = axes($("trk"), 0, 1.2, 0, 1, [[0, "0"], [.3, "0.3"], [.6, "0.6"], [.9, "0.9"], [1.2, "1.2"]], [[0, "0"], [.5, "0.5"], [1, "1"]]);
    $("trk-k-o").textContent = fmt(m) + " of 15,876"; line(a, time, tube.exact, COL.white, true); line(a, time, run.ms, mode === "sites" ? COL.orange : COL.cyan);
    const b = sets[mode + m] || sets["frame" + m], off = 3 * S * S; $("trk-cap").textContent = "Kept configurations at time 0.6/J";
    const g = $("trk-m").getContext("2d"); g.fillStyle = COL.bg; g.fillRect(0, 0, S, S); g.fillStyle = mode === "sites" ? COL.orange : COL.cyan;
    for (let i = 0; i < S * S; i++) if ((b[(off + i) >> 3] >> (7 - ((off + i) & 7))) & 1) g.fillRect(i % S, (i / S) | 0, 1, 1);
    $("trk-r").innerHTML = `<strong>${run.err.toFixed(4)}</strong>error of the curve${full ? ", nothing is dropped" : ""}`;
    if (run.err < .01 && m <= 1000) win(3, `Done. With two passes, ${fmt(m)} configurations bring the error to ${run.err.toFixed(4)}. On fixed sites the same budget gives ${tr.runs.sites[m].err.toFixed(2)}.`);
  }
  $("trk-k").oninput = drawTrack; segment("trk-mode", [["Fixed sites", "sites"], ["Moving frame", "frame"], ["Moving frame, two passes", "two"]], "sites", v => { mode = v; drawTrack(); }); drawTrack();

  // ---------------------------------------------------------------- level 4, live
  const F = [.05, .1, .2, .3, .4], EN = P.prepare(1, 4, 0), dice = P.rng(Date.now() & 0xffffffff), NB = 50, LO = 0, HI = 1.2; let rolls = [], last = null, det = null;
  function drawCopy(c, kept, ramp) { const g = c.getContext("2d"), R = RAMP[ramp]; g.fillStyle = "#05060f"; g.fillRect(0, 0, 64, 64); if (kept) kept.forEach((k, i) => { if (k) { g.fillStyle = R[2 + Math.min(3, Math.floor(EN.amp[i] * 64 * 1.6))]; g.fillRect(i % 64, i >> 6, 1, 1); } }); }
  function drawAvg() {
    const c = $("avg-h"), bins = new Array(NB).fill(0); rolls.forEach(v => { bins[Math.min(NB - 1, Math.max(0, Math.floor((v - LO) / (HI - LO) * NB)))]++; });
    const top = Math.max(10, ...bins) * 1.1, a = axes(c, LO, HI, 0, top, [[0, "0"], [.3, "0.3"], [.6, "0.6"], [.9, "0.9"], [1.2, "1.2"]], []); a.g.fillStyle = COL.cyan;
    bins.forEach((n, i) => { const x = Math.round(a.X(LO + i * (HI - LO) / NB)), x2 = Math.round(a.X(LO + (i + 1) * (HI - LO) / NB)); if (n) a.g.fillRect(x + 1, Math.round(a.Y(n)), x2 - x - 1, Math.round(a.Y(0)) - Math.round(a.Y(n))); });
    for (const [v, col] of [[det.value, COL.orange], [EN.exact, COL.white]]) { a.g.fillStyle = col; a.g.fillRect(Math.round(a.X(v)), 6, 2, 108); }
    const mean = rolls.reduce((s, v) => s + v, 0) / rolls.length, se = Math.sqrt(rolls.reduce((s, v) => s + (v - mean) ** 2, 0) / Math.max(1, rolls.length - 1) / rolls.length);
    drawCopy($("avg-a"), last && last.keptA, "fwd"); drawCopy($("avg-b"), last && last.keptB, "bwd");
    $("avg-r").innerHTML = `<b>White line</b>, exact value ${EN.exact.toFixed(3)}. <b class="fwd">Orange line</b>, always keeping the largest: ${det.value.toFixed(3)}.<br><b class="cy">Random choices</b>: ` + (rolls.length ? `average of ${rolls.length} roll${rolls.length > 1 ? "s" : ""} ${mean.toFixed(3)}${rolls.length > 9 ? " ± " + se.toFixed(3) : ""}.` : "not rolled yet.");
    if (rolls.length >= 50) win(4, `Done. After ${rolls.length} rolls the average is ${mean.toFixed(3)} ± ${se.toFixed(3)} and the exact value is ${EN.exact.toFixed(3)}. Always keeping the largest gives ${det.value.toFixed(3)}, however often you repeat it.`);
  }
  const budget = () => Math.round(F[+$("avg-f").value] * P.D); let queue = 0;
  function reset() { rolls = []; last = null; queue = 0; det = P.dropSmallest(EN, budget()); $("avg-f-o").textContent = Math.round(100 * F[+$("avg-f").value]) + "%"; add(1); }
  function run() { for (let i = 0; i < 2 && queue > 0; i++, queue--) { last = P.roll(EN, budget(), dice); rolls.push(last.value); } drawAvg(); if (queue > 0) requestAnimationFrame(run); }
  const add = n => { const idle = queue <= 0; queue += n; if (idle) run(); }; $("avg-1").onclick = () => add(1); $("avg-50").onclick = () => add(50); $("avg-f").oninput = reset; reset();          // the page opens with one roll

  // ---------------------------------------------------------------- level 5
  const E = T.echo; let draws = 6;
  function drawSigns() {
    const W = +$("sg-w").value, kept = new Set(LY.order.slice(0, W)), c = $("sg"), g = c.getContext("2d"), r = P.rng(77), mid = []; g.fillStyle = COL.bg; g.fillRect(0, 0, c.width, c.height);
    LY.order.forEach((w, i) => { mid[w] = 9 + (i % 2 ? -Math.ceil(i / 2) : i / 2); }); const X = t => 8 + t * (c.width - 16) / LY.moments, Y = w => 8 + (mid[w] - .5) * 10 - 4;
    for (let w = 0; w < NW; w++) { const y = Math.round(Y(w)); if (kept.has(w)) { g.fillStyle = w === LY.M ? COL.cyan : LY.B.includes(w) ? COL.orange : COL.white; g.fillRect(8, y, c.width - 16, 2); } else { g.fillStyle = "#3a3f86"; for (let x = 8; x < c.width - 8; x += 5) g.fillRect(x, y, 3, 1); } }
    for (const [t, a, b] of LY.gates) { const x = Math.round(X(t + .5)), ka = kept.has(a), kb = kept.has(b), s = r() < .5; if (ka && kb) { const p = Math.round(Math.min(Y(a), Y(b))), q = Math.round(Math.max(Y(a), Y(b))); g.fillStyle = COL.cyan; g.fillRect(x, p, 1, q - p + 2); g.fillRect(x - 1, p - 1, 3, 4); g.fillRect(x - 1, q - 1, 3, 4); } else if (ka || kb) { const y = Math.round(Y(ka ? a : b)); g.fillStyle = COL.bg; g.fillRect(x - 4, y - 3, 10, 8); g.fillStyle = COL.violet; g.fillRect(x - 2, y, 6, 2); if (s) g.fillRect(x, y - 2, 2, 6); } }
    const wi = E.W.indexOf(W), v = E.values.map(k => { const a = k[wi].slice(0, draws); return a.reduce((s, x) => s + x, 0) / a.length; }), rho = corr(E.exact, v), flat = !(rho === rho) || Math.max(...v.map(Math.abs)) < 1e-9, snr = flat || rho <= 0 ? 0 : 1 / Math.sqrt(2 * (1 - rho));
    scatter($("sg-s"), E.exact, v, -.08, .02, [[-.08, "-0.08"], [-.04, "-0.04"], [0, "0"]], COL.cyan, true); $("sg-w-o").textContent = W + " of 18";
    $("sg-r").innerHTML = flat ? "<strong>No signal</strong>Too few worldlines: the measured qubit and the flipped qubit are no longer connected." : `<strong>SNR ${snr.toFixed(1)}</strong>correlation ${rho.toFixed(3)} with the exact values, 2<sup>${W}</sup> = ${fmt(2 ** W)} configurations instead of ${fmt(2 ** 18)}`;
    if (snr > 3 && W < 18) win(5, `Done. ${W} of 18 worldlines reach an SNR of ${snr.toFixed(1)} with ${W === 17 ? "half" : "1/" + 2 ** (18 - W)} of the configurations.${W > 14 ? " Can you do it with fewer?" : ""}`);
  }
  $("sg-w").oninput = drawSigns; segment("sg-n", [["1", 1], ["6, averaged", 6]], 6, n => { draws = n; drawSigns(); }); drawSigns();

  // ---------------------------------------------------------------- level 6
  const B = T.boss, rho = corr(B.ours, B.processor), rd = s => 1 - 1 / (2 * s * s), ours = s => { const x = 2 - 2 * rho / rd(s); return x > 0 ? 1 / Math.sqrt(x) : Infinity; };
  scatter($("bs-s"), B.processor, B.ours, -.065, .01, [[-.06, "-0.06"], [-.03, "-0.03"], [0, "0"]], COL.cyan, false);
  function drawBoss() {
    const s = +$("bs-d").value, o = ours(s), w = v => Math.min(100, 100 * v / 8); $("bs-d-o").textContent = s.toFixed(2);
    $("bs-b").innerHTML = `<span>PathTube</span><div style="width:${w(o)}%;background:${COL.cyan}"></div><span>${o > 99 ? "very large" : o.toFixed(1)}</span><span>Processor</span><div style="width:${w(s)}%;background:${COL.orange}"></div><span>${s.toFixed(1)}</span>`;
    $("bs-r").innerHTML = `<strong>${o > s ? "PathTube is closer to the exact values" : "The processor is closer to the exact values"}</strong>measured agreement ρ<sub>obs</sub> = ${rho.toFixed(2)}${s <= 3 ? ", processor within Google's estimate of 2 to 3" : ", processor above Google's estimate of 2 to 3"}`;
    if (o <= s) win(6, "Done. The processor would need an SNR of about 3.3, above the 2 to 3 that Google estimates for it. At an SNR of 3, that of PathTube is 3.7.");
  }
  $("bs-d").oninput = drawBoss; drawBoss();
  document.documentElement.dataset.ready = "1";
})().catch(e => { console.error(e); document.querySelector("header p").textContent = "The page could not load its data. A recent version of Chrome, Firefox or Safari is needed."; });
