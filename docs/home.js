/* The home page. Everything is drawn from home_data.js, which make_home_data.py calculates: Feynman paths of a quantum echo on a ring of qubits,
   for several strengths of the magnetic field. */
(function () {
  "use strict";
  const G = window.Gallery, HOME = window.HOME, STEPS = HOME.steps, rows = Uint8Array.from(atob(HOME.rows), ch => ch.charCodeAt(0));

  // The height of path n after l of the points in time, from -1 to 1. The largest contributions sit in the middle.
  const height = (field, n, l) => l < 1 ? 0 : rows[(field * HOME.paths + n) * STEPS + l - 1] / 127 - 1;

  // ---- the picture
  const rgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
  const BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5].map(v => v / 16), dither = (x, y) => BAYER[(y & 3) * 4 + (x & 3)];
  const ramp = (colors, t, x, y) => {
    const last = colors.length - 1; return colors[Math.min(last, Math.floor(Math.max(0, Math.min(.9999, t)) * last + dither(x, y) * .999))];
  };
  const SKY = ["#05060f", "#080a1c", "#0d1030", "#171446", "#271a5e", "#3d2078"].map(rgb), STAR = ["#3a4a7a", "#3a4a7a", "#5f74a8", "#8fa6d6",
    "#cfe0ff"].map(rgb), LETTER = ["#ffffff", "#bff8ff", "#5fe6f0", "#35a8f0", "#6a6cf0", "#b060e8"].map(rgb);
  const LINES = ["#1d1c4e", "#3b3f9a", "#2f6fc0", "#19b4cc", "#7df6f0", "#e4feff", "#ffffff"].map(rgb), ORANGE = rgb("#ffb347"),
    GLOW = ["#000000", "#06203a", "#06314a", "#0b5f7c", "#1595a8"].map(rgb);
  const LETTERS = { P: "11110100011000111110100001000010000", A: "01110100011000111111100011000110001", T: "11111001000010000100001000010000100",
    H: "10001100011000111111100011000110001", U: "10001100011000110001100011000101110", B: "11110100011000111110100011000111110",
    E: "11111100001000011110100001000011111" };
  const canvas = document.getElementById("hero"), g = canvas.getContext("2d");
  let W, H, image, sky, front, light, glow, chosen, middle, from, to, shown = 0;

  function noise(sx, sy, seed) {
    const r = G.random(seed), n = Math.ceil(W / sx) + 2, a = Array.from({ length: n * (Math.ceil(H / sy) + 2) }, r),
      soft = t => t * t * (3 - 2 * t);
    return (x, y) => {
      const u = x / sx, v = y / sy, j = Math.floor(u), i = Math.floor(v), h = soft(u - j), f = soft(v - i), k = i * n + j;
      return (a[k] * (1 - h) + a[k + 1] * h) * (1 - f) + (a[k + n] * (1 - h) + a[k + n + 1] * h) * f;
    };
  }
  function scenery() {
    const small = innerWidth < 700, scale = small ? 2 : 3, letter = small ? Math.max(2, Math.floor(innerWidth / scale / 54)) : 6;
    W = Math.ceil(document.documentElement.clientWidth / scale); H = small ? 142 : 160; canvas.width = W; canvas.height = H;
    canvas.style.width = `${W * scale}px`;
    image = g.createImageData(W, H); sky = new Array(W * H); front = new Array(W * H); light = new Float64Array(W * H);
    glow = new Float64Array(W * H); chosen = new Uint8Array(W * H);
    const wide = Math.min(W - 24, 330); from = Math.round((W - wide) / 2); to = from + wide; middle = small ? 88 : 104;
    const big = noise(90, 40, 1), mid = noise(36, 18, 2), fine = noise(14, 9, 3), r = G.random(7);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const cloud = .5 * big(x, y) + .3 * mid(x, y) + .2 * fine(x, y),
        band = Math.exp(-(((y - middle + 20 - 16 * Math.sin(x / 70 + 1)) / 40) ** 2)) * Math.min(1, (H - y) / 40);
      sky[y * W + x] = ramp(SKY, (cloud - .28) * 1.7 * (.2 + .8 * band) * Math.min(1, (H - y) / 40), x, y);
    }
    for (let i = 0; i < W * H / 170; i++) sky[Math.floor(r() * H) * W + Math.floor(r() * W)] = STAR[Math.floor(r() * 5)];
    // the letters: a halo, a shadow, a dark outline, and the colors from white to violet
    const k = letter, word = "PATHTUBE", x0 = Math.round((W - (word.length * 6 - 1) * k) / 2), y0 = small ? 16 : 18, set = new Set();
    [...word].forEach((ch, n) => { for (let i = 0; i < 35; i++) if (LETTERS[ch][i] === "1") for (let a = 0; a < k; a++) for (let b = 0; b < k; b++)
      set.add((y0 + Math.floor(i / 5) * k + b) * W + x0 + (n * 6 + i % 5) * k + a); });
    const near = (at, reach, act) => { for (let a = -reach; a <= reach; a++) for (let b = -reach; b <= reach; b++) act(at + b * W + a, a, b); };
    const violet = rgb("#6a2fb0"), dark = rgb("#0b0a24"), halo = rgb("#2a1f7a"), d = k > 4 ? 2 : 1, reach = k > 4 ? 4 : 2;
    set.forEach(at => near(at, reach, (p, a, b) => {
      if (a * a + b * b < reach * reach + 2 && dither(p % W, Math.floor(p / W)) < .45) sky[p] = halo;
    }));
    set.forEach(at => near(at + d * W + d, 1, p => { front[p] = dark; })); set.forEach(at => { front[at + d * W + d] = violet; });
    set.forEach(at => near(at, 1, p => { front[p] = dark; }));
    set.forEach(at => { const y = Math.floor(at / W); front[at] = set.has(at - W) ? ramp(LETTER, (y - y0) / (7 * k - 1), at % W, y) : LETTER[0]; });
  }

  const center = x => { const s = (x - from) / (to - from); return middle + 6 * Math.sin(2 * Math.PI * s * 1.15 + .4) - 4 * s; };
  const falloff = [...Array(19).keys()].map(k => Math.exp(-((k - 9) ** 2) / 24)), CHOSEN = 4;
  /* The paths on the pixel grid. They wind around each other a little, so that paths through the same configurations remain visible as a bundle. */
  function trace(field) {
    light.fill(0); glow.fill(0); chosen.fill(0); const span = (to - from) / STEPS, high = H - 12 - middle;
    for (let n = 0; n < HOME.paths; n++) {
      let last = null;
      for (let x = from; x <= to; x++) {
        const s = (x - from) / span, l = Math.min(STEPS - 1, Math.floor(s)), f = s - l, soft = f * f * (3 - 2 * f);
        const wind = 3.4 * Math.min(1, s, STEPS - s) * Math.sin(2 * Math.PI * (4.5 * s / STEPS + n / 9)),
          y = Math.round(center(x) + wind + high * (height(field, n, l) * (1 - soft) + height(field, n, l + 1) * soft));
        for (let q = last === null ? y : Math.min(last + 1, y); q <= (last === null ? y : Math.max(last - 1, y)); q++) if (q >= 0 && q < H) {
          light[q * W + x]++; if (n === CHOSEN) chosen[q * W + x] = 1;
        }
        for (let d = -9; d <= 9; d++) if (y + d >= 0 && y + d < H) glow[(y + d) * W + x] += falloff[d + 9];
        last = y;
      }
    }
  }
  function node(x, y, ring, core) {
    for (let a = -7; a <= 7; a++) for (let b = -7; b <= 7; b++) {
      const d = Math.hypot(a, b), color = d < 3.2 ? core : d < 5.2 ? "#0b0a24" : d < 6.5 ? ring : null;
      if (color) { g.fillStyle = color; g.fillRect(x + a, y + b, 1, 1); }
    }
  }
  function draw() {
    const D = image.data;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const at = y * W + x; let c = front[at];
      if (!c) {
        c = sky[at];
        if (x < shown && glow[at] > .5) {
          const t = ramp(GLOW, Math.min(.95, .11 * Math.sqrt(glow[at])), x, y);
          c = [Math.max(c[0], t[0]), Math.max(c[1], t[1]), Math.max(c[2], t[2])];
          if (light[at]) c = ramp(LINES, .1 + .125 * Math.log2(light[at]), x, y);
          if (chosen[at]) c = ORANGE;
        }
      }
      D[4 * at] = c[0]; D[4 * at + 1] = c[1]; D[4 * at + 2] = c[2]; D[4 * at + 3] = 255;
    }
    g.putImageData(image, 0, 0); node(from, Math.round(center(from)), "#7df6f0", "#ffffff"); node(to, Math.round(center(to)), "#ffb347", "#fff2c8");
  }

  // ---- the page
  const input = document.getElementById("spread"), read = document.getElementById("spread-read");
  const about = n => (n < 1000 ? n : +n.toPrecision(2)).toLocaleString("en");
  function update() {
    const field = +input.value, kept = HOME.kept[field]; trace(field); draw();
    const needs = [["Tracking engine", HOME.tracking[field]], ["Averaging engine", HOME.averaging[field]]];
    const best = Math.min(...needs.map(need => need[1]));
    read.innerHTML = `<strong>Configurations needed for a 10% error, out of ${(2 ** HOME.qubits).toLocaleString("en")}</strong><span class="engines">`
      + needs.map(([name, n]) => `<span class="${n === best ? "best" : ""}">${name} <b>${about(n)}</b></span>`).join("") + "</span>"
      + (needs[0][1] === best ? "The tracking engine keeps the configurations with the largest amplitudes."
        : `The averaging engine keeps ${kept} worldlines and turns the other ${HOME.qubits - kept} into random signs.`);
  }
  scenery(); update(); input.addEventListener("input", () => { shown = W; update(); });
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) { shown = W; draw(); } else {
    let begin = 0;
    const tick = t => {
      begin = begin || t; shown = Math.max(shown, from + (t - begin) / 900 * (to - from)); draw(); if (shown < to) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }
  let size = W; addEventListener("resize", () => {
    if (Math.ceil(document.documentElement.clientWidth / (innerWidth < 700 ? 2 : 3)) !== size) { scenery(); size = W; shown = W; update(); }
  });
  G.titles();

  // 65 qubits: 50 circuits, as in the last level of the tutorial
  G.chart(document.getElementById("echo"), { x: [-.026, .005], y: [-.065, .005], xt: [[-.02, "-0.02"], [-.01, "-0.01"], [0, "0"]],
    yt: [[-.06, "-0.06"], [-.03, "-0.03"], [0, "0"]], left: 26,
    series: [{ x: HOME.echo.processor, y: HOME.echo.ours, color: G.COL.cyan, dots: true }] });

  // The pictures of the examples, whose data arrives last, play once when they are pointed at
  addEventListener("load", () => document.querySelectorAll("canvas[data-scene]").forEach(c => {
    const scene = u => window.scenes[c.dataset.scene](c.getContext("2d"), u), still = +c.dataset.at; let begin = 0, running = false; scene(still);
    const tick = t => {
      begin = begin || t; const u = (t - begin) / 3000; running = u < 1; scene(running ? u : still);
      if (running) requestAnimationFrame(tick); else begin = 0;
    };
    const play = () => { if (!running) { running = true; requestAnimationFrame(tick); } };
    c.parentNode.addEventListener("pointerenter", play); c.parentNode.addEventListener("focus", play);
  }));
})();
