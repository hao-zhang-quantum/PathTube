/* Drawing and controls that the pages of the example library share. Everything is drawn on small canvases and enlarged. */
window.Gallery = (function () {
  "use strict";
  const COL = { bg: "#080a1c", grid: "#1b1e48", axis: "#6a5fd0", text: "#d6daf2", cyan: "#5fe6f0", orange: "#ffb347", violet: "#b9a2ff",
    blue: "#6db3ff",
    dim: "#5a5fb8", white: "#ffffff", bond: "#3a3f86" };
  const RAMP = {
    up: ["#1b1e48", "#4a2f1c", "#7d4714", "#c97a1e", "#ffb347", "#fff2c8"], down: ["#1b1e48", "#163a6e", "#1c5aa8", "#3c86d8", "#6db3ff", "#e0f0ff"],
    cyan: ["#10132f", "#06314a", "#0b5f7c", "#1595a8", "#5fe6f0", "#ffffff"],
      violet: ["#10132f", "#1d1646", "#44348c", "#7e63d6", "#b9a2ff", "#ffffff"] };
  const step = (ramp, v) => RAMP[ramp][Math.max(0, Math.min(5, Math.round(v * 5)))];
  const signed = v => step(v >= 0 ? "up" : "down", Math.abs(v));                       // -1 blue, 0 dark, +1 orange
  const FONT = { A: "01110100011000111111100011000110001", B: "11110100011000111110100011000111110", C: "01110100011000010000100001000101110", 
    D: "11110100011000110001100011000111110", E: "11111100001000011110100001000011111", F: "11111100001000011110100001000010000", 
    G: "01110100011000010111100011000101110", H: "10001100011000111111100011000110001", I: "11111001000010000100001000010011111", 
    K: "10001100101010011000101001001010001", L: "10000100001000010000100001000011111", M: "10001110111010110101100011000110001", 
    N: "10001110011010110011100011000110001", O: "01110100011000110001100011000101110", P: "11110100011000111110100001000010000", 
    Q: "01110100011000110001101011001001101", R: "11110100011000111110101001001010001", S: "01111100001000001110000010000111110", 
    T: "11111001000010000100001000010000100", U: "10001100011000110001100011000101110", V: "10001100011000110001100010101000100", 
    Y: "10001100010101000100001000010000100", 5: "11111100001111000001000011000101110", 6: "01110100001000011110100011000101110", 
    J: "00111000100001000010000101001001100", W: "10001100011000110101101011101110001", X: "10001100010101000100010101000110001", 
    Z: "11111000010001000100010001000011111" };
  const TINY = { 0: "111101101101111", 1: "010110010010111", 2: "111001111100111", 3: "111001111001111", 4: "101101111001001", 5: "111100111001111", 
    6: "111100111101111", 7: "111001001001001", 8: "111101111101111", 9: "111101111001111", ".": "000000000000010", "-": "000000111000000", 
    "/": "001001010100100", J: "001001001101111", k: "100101110101101",
    A: "010101111101101", B: "110101110101110", C: "011100100100011", D: "110101101101110", E: "111100110100111", F: "111100110100100",
    G: "011100101101011", H: "101101111101101", I: "111010010010111", K: "101101110101101", L: "100100100100111", M: "101111111101101",
    N: "110101101101101", O: "111101101101111", P: "111101111100100", R: "110101110101101", S: "011100010001110", T: "111010010010010",
    U: "101101101101111", W: "101101111111101", X: "101101010101101", Y: "101101010010010", Z: "111001010100111", "+": "000010111010000" };

  // ---- small helpers
  const el = (tag, attributes, html) => {
    const e = document.createElement(tag); Object.assign(e, attributes || {}); if (html !== undefined) e.innerHTML = html; return e;
  };
  const random = seed => { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; };
  const show = (v, digits = 3) => (v < 0 ? "\u2212" : "") + Math.abs(v).toFixed(digits);
  const nearest = (times, t) => {
    let best = 0; times.forEach((x, i) => { if (Math.abs(x - t) < Math.abs(times[best] - t)) best = i; }); return best;
  };

  // ---- pictures
  function line(g, x0, y0, x1, y1, color, width = 1) {
    const n = Math.max(1, Math.round(Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0)))), d = (width - 1) >> 1; g.fillStyle = color;
    for (let k = 0; k <= n; k++) g.fillRect(Math.round(x0 + (x1 - x0) * k / n) - d, Math.round(y0 + (y1 - y0) * k / n) - d, width, width);
  }
  function tile(g, x, y, size, color, frame) {
    const h = size >> 1, a = Math.round(x) - h, b = Math.round(y) - h; g.fillStyle = frame || COL.bg; g.fillRect(a - 1, b - 1, size + 2, size + 2);
    g.fillStyle = color; g.fillRect(a, b, size, size);
  }
  function spin(g, x, y, size, v, error = 0) {                                          // a tile, and an arrow that says the sign as well
    if (error === null || error > .1) { tile(g, x, y, size, COL.bg); const h = size >> 1; g.fillStyle = COL.dim;      // not accurate enough to show
      for (let a = -h; a <= h; a++) for (let b = -h; b <= h; b++) if ((a + b) % 2 === 0) g.fillRect(Math.round(x) + a, Math.round(y) + b, 1, 1);
      return; }
    tile(g, x, y, size, signed(v)); if (Math.abs(v) < .1 || size < 7) return;
    const X = Math.round(x), Y = Math.round(y), s = v > 0 ? 1 : -1; g.fillStyle = Math.abs(v) > .5 ? "#10132f" : COL.text;
    g.fillRect(X, Y - 2, 1, 5); g.fillRect(X - 1, Y - s, 3, 1); if (size > 9) g.fillRect(X - 2, Y, 5, 1);
  }
  function clear(g) { g.fillStyle = COL.bg; g.fillRect(0, 0, g.canvas.width, g.canvas.height); }
  function tiny(g, s, x, y, color, align) { s = String(s); if (align) x -= Math.round((s.length * 4 - 1) * align); g.fillStyle = color;
    [...s].forEach((ch, i) => {
      const f = TINY[ch];
      if (f) for (let k = 0; k < 15; k++) if (f[k] === "1") g.fillRect(Math.round(x) + i * 4 + k % 3, Math.round(y) + ((k / 3) | 0), 1, 1);
    });
    }

  /* Curves with error bands. o: { x: [from, to], y: [from, to], xt, yt: ticks [value, text], series: [{ x, y, e, color, dash, dots }], at, cut }
     A curve ends where its estimated error is larger than `cut`. */
  function chart(canvas, o) {
    const g = canvas.getContext("2d"), L = o.left || 22, B = 12, w = canvas.width - L - 5, h = canvas.height - B - 5, cut = o.cut || Infinity;
    const X = v => L + (v - o.x[0]) / (o.x[1] - o.x[0]) * w, Y = v => 5 + (o.y[1] - v) / (o.y[1] - o.y[0]) * h,
      inside = y => Math.max(5, Math.min(5 + h, y));
    clear(g);
    for (const [v, s] of o.yt) { g.fillStyle = COL.grid; g.fillRect(L, Math.round(Y(v)), w, 1); tiny(g, s, L - 3, Y(v) - 2, COL.text, 1); }
    for (const [v, s] of o.xt) {
      g.fillStyle = COL.grid; g.fillRect(Math.round(X(v)), 5, 1, h); tiny(g, s, X(v), 5 + h + 4, COL.text, v === o.x[1] ? 1 : .5);
    }
    if (o.at !== undefined) { g.fillStyle = COL.dim; g.fillRect(Math.round(X(o.at)), 5, 1, h); }
    for (const s of o.series) {
      let last = null; const good = i => !s.e || (s.e[i] !== null && s.e[i] <= cut);
      for (let i = 0; i < s.x.length && good(i); i++) {
        const q = [X(s.x[i]), Y(s.y[i])];
        if (s.e && last) for (let x = Math.round(last[0]); x < Math.round(q[0]); x++) {   // the band, every second pixel
          const f = (x - last[0]) / (q[0] - last[0]), y = last[1] + f * (q[1] - last[1]),
            d = (s.e[i - 1] + f * (s.e[i] - s.e[i - 1])) / (o.y[1] - o.y[0]) * h;
          g.fillStyle = s.color; for (let k = Math.round(inside(y - d)); k <= inside(y + d); k++) if ((x + k) % 2 === 0) g.fillRect(x, k, 1, 1); }
        last = q; }
      last = null; let drawn = 0;
      for (let i = 0; i < s.x.length && good(i); i++) {
        const q = [X(s.x[i]), Y(s.y[i])], ok = q[1] >= 4 && q[1] <= 6 + h;
        if (last && ok && !s.dots) { const n = Math.max(1,
          Math.ceil(Math.max(Math.abs(q[0] - last[0]), Math.abs(q[1] - last[1])))); g.fillStyle = s.color;
          for (let k = 0; k <= n; k++) {
            const x = Math.round(last[0] + (q[0] - last[0]) * k / n);
            if (!s.dash || drawn++ % 7 < 4) g.fillRect(x, Math.round(last[1] + (q[1] - last[1]) * k / n), 1, 2);
          } }
        if (ok && s.dots) { g.fillStyle = s.color; g.fillRect(Math.round(q[0]) - 1, Math.round(q[1]) - 1, 4, 4); }
        last = ok ? q : null; }
    }
    g.strokeStyle = COL.axis; g.strokeRect(L + .5, 5.5, w, h);
    canvas.toTime = px => o.x[0] + (px - L) / w * (o.x[1] - o.x[0]);
  }

  // ---- page parts
  function figure(row, title, width, height) {
    const f = el("figure"), canvas = el("canvas", { width, height }), read = el("div", { className: "read" });
    f.append(el("figcaption", {}, title), canvas, read); row.append(f);
    canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", title.replace(/<[^>]*>/g, ""));
    return { f, canvas, g: canvas.getContext("2d"), read, caption: f.firstChild };
  }
  /* Calls act(index) with the site under the pointer (or null), for sites given as [x, y] in canvas pixels. */
  function pointer(canvas, sites, reach, act, click) {
    const find = e => { const r = canvas.getBoundingClientRect(), x = (e.clientX - r.left) * canvas.width / r.width,
      y = (e.clientY - r.top) * canvas.height / r.height;
      let best = null, close = reach; sites().forEach(([a, b], i) => { const d = Math.hypot(a - x, b - y); if (d < close) { close = d; best = i; } });
      return best; };
    canvas.addEventListener("pointermove", e => act(find(e))); canvas.addEventListener("pointerleave", () => act(null));
    if (click) { canvas.style.cursor = "pointer"; canvas.addEventListener("click", e => { const i = find(e); if (i !== null) click(i); }); }
  }
  function slider(controls, name, values, first, text, act) {
    const label = el("label", {}, `${name} `), output = el("output"),
      input = el("input", { type: "range", min: 0, max: values.length - 1, value: first });
    const update = () => { output.textContent = text(values[+input.value]); act(values[+input.value], +input.value); };
    label.append(output, input); controls.append(label); input.oninput = update; output.textContent = text(values[first]);
    return { input, stop() {}, set: i => { input.value = i; update(); }, get value() { return values[+input.value]; }, get index() { return +input.value; } };
  }
  function buttons(controls, name, items, first, act) {
    const box = el("div", { className: "seg" }), all = items.map(([text, value]) => { const b = el("button", { type: "button" }, text);
      b.onclick = () => { all.forEach(x => x.setAttribute("aria-pressed", x === b)); act(value); }; b.setAttribute("aria-pressed", value === first);
      return b; });
    box.append(el("span", {}, name), ...all); controls.append(box); return box;
  }
  function player(controls, s, seconds = 5) {
    const b = el("button", { type: "button", className: "go" }, "Play"); let running = 0; controls.append(b);
    const stop = () => { cancelAnimationFrame(running); running = 0; b.textContent = "Play"; };
    b.onclick = () => { if (running) return stop(); const last = +s.input.max, from = s.index >= last ? 0 : s.index,
      start = performance.now(); b.textContent = "Stop";
      const tick = now => {
        const i = Math.min(last, from + Math.floor((now - start) / 1000 / seconds * last)); if (i !== s.index) s.set(i); if (i >= last) return stop();
        running = requestAnimationFrame(tick);
      };
      s.set(from); running = requestAnimationFrame(tick); };
    s.input.addEventListener("pointerdown", stop); s.input.addEventListener("input", stop); s.stop = stop;
  }
  function follow(canvas, s, times) {                                                    // the time can be dragged on the curve as well
    const go = e => {
      const r = canvas.getBoundingClientRect(); s.set(nearest(times, canvas.toTime((e.clientX - r.left) * canvas.width / r.width)));
    };
    canvas.style.cursor = "ew-resize"; canvas.style.touchAction = "pan-y";
    canvas.addEventListener("pointerdown", e => { canvas.setPointerCapture(e.pointerId); s.stop(); go(e); });
    canvas.addEventListener("pointermove", e => { if (e.buttons) go(e); });
  }
  const swatch = (color, dash) => dash ? `repeating-linear-gradient(90deg, ${color} 0 6px, transparent 6px 10px)` : color;
  const legend = items => {
    const entries = items.map(([color, text, dash]) => `<span><i style="background:${swatch(color, dash)}"></i>${text}</span>`);
    return `<span class="legend">${entries.join("")}</span>`;
  };
  const scale = (ramp, from, to) => {
    const steps = ramp.map(color => `<i style="background:${color}"></i>`).join("");
    return `<span class="legend"><span>${from}</span><span class="scale">${steps}</span><span>${to}</span></span>`;
  };
  const UNKNOWN = `<span class="legend"><span><i class="unknown"></i>error above 0.1</span></span>`;
  const UPDOWN = [...RAMP.down].reverse().concat(RAMP.up.slice(1));

  function titles() {
    document.querySelectorAll("[data-pixel]").forEach(h => {
      const s = h.textContent.trim(), c = el("canvas", { width: s.length * 6 + 1, height: 9 }), g = c.getContext("2d");
      const colors = ["#ffffff", "#d4fbff", "#9af2f8", "#5fe6f0", "#4fb6ee", "#6b8ff0", "#8f6fe8"];
      for (const [shadow, d] of [["#3b1c78", 1], [null, 0]]) [...s.toUpperCase()].forEach((ch,
        i) => { const f = FONT[ch]; if (f) for (let k = 0; k < 35; k++) if (f[k] === "1") {
        g.fillStyle = shadow || colors[(k / 5) | 0]; g.fillRect(i * 6 + k % 5 + d, ((k / 5) | 0) + d, 1, 1); } });
      c.setAttribute("aria-hidden", "true"); h.innerHTML = `<span class="sr">${s}</span>`; h.append(c);
    });
    const c = document.getElementById("stars"), g = c.getContext("2d"), r = random(4); c.width = 480; c.height = 300;
    for (let i = 0; i < 260; i++) {
      g.fillStyle = ["#1b2348", "#26325c", "#3a4a7a", "#5f74a8"][(r() * 4) | 0]; g.fillRect((r() * 480) | 0, (r() * 300) | 0, 1, 1);
    }
    document.querySelectorAll("pre[data-copy]").forEach(p => { const b = el("button", { type: "button", className: "copy" },
      "Copy"); p.parentNode.append(b);
      b.onclick = async () => {
        try { await navigator.clipboard.writeText(p.textContent); b.textContent = "Copied"; } catch (e) {
          b.textContent = "Select and copy"; getSelection().selectAllChildren(p);
        } setTimeout(() => { b.textContent = "Copy"; }, 1600);
      };
      });
  }
  return { COL, RAMP, UPDOWN, UNKNOWN, step, signed, el, random, show, nearest, line, tile, spin, clear, tiny, chart, figure, pointer, slider,
    buttons, player, follow, legend, scale, titles };
})();
