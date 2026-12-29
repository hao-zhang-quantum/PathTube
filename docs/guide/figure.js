// The slider of a figure, and the line that reads out the value under the pointer. Everything was drawn by build.py; this only exchanges it.
"use strict";
(() => {
  const figure = document.querySelector("figure[data-figure]");
  if (!figure) return;
  const { labels, spoken, panels } = window.FIGURES[figure.dataset.figure];
  const slider = figure.querySelector("#setting"), output = figure.querySelector("output"), read = figure.querySelector(".read");
  const drawn = [...figure.querySelectorAll(".panel")], cells = new Map();
  let last = null;

  const numbers = text => {
    if (!cells.has(text)) cells.set(text, new Int16Array(Uint8Array.from(atob(text), c => c.charCodeAt(0)).buffer));
    return cells.get(text);
  };
  const signed = (value, digits) => value.toFixed(digits).replace("-", "−");
  const place = ([name, first, step], index) => `${name} ${signed(first + step * index, Number.isInteger(step) ? 0 : 2)}`;

  function show() {
    const frame = +slider.value;
    output.innerHTML = labels[frame];
    slider.setAttribute("aria-valuetext", spoken[frame]);
    drawn.forEach((element, number) => {
      const panel = panels[number];
      if (panel.images) element.querySelectorAll("[data-image] image").forEach((image, theme) => image.setAttribute("href", panel.images[frame][theme]));
      if (panel.position) element.querySelector("[data-position]").setAttribute("d", panel.position[frame]);
      if (panel.series) panel.series.forEach((series, i) => {
        if (series.paths.length < 2) return;
        element.querySelectorAll("[data-path]")[i].setAttribute("d", series.paths[frame]);
        element.querySelectorAll("[data-bars]")[i].setAttribute("d", series.bars[frame]);
      });
    });
    if (last) report(...last);
  }

  // The value at a point, given as shares of the width and the height of the panel
  function report(number, x, y) {
    const panel = panels[number], frame = +slider.value, [left, top, width, height] = panel.box;
    last = [number, x, y];
    const across = (x - left) / width, down = (y - top) / height;
    if (panel.kind === "curve") {
      if (across < 0 || across > 1) return forget();
      const [low, high] = panel.range, wanted = low + across * (high - low);
      const texts = panel.series.map(series => {
        const nearest = series.x.reduce((best, one, i) => Math.abs(one - wanted) < Math.abs(series.x[best] - wanted) ? i : best, 0);
        return { at: series.x[nearest], name: series.name, main: series.main, value: series.values[series.values.length > 1 ? frame : 0][nearest], error: series.errors?.[frame][nearest] };
      });
      const main = texts.find(text => text.main), same = texts.filter(text => Math.abs(text.at - main.at) < (high - low) / 100);
      read.textContent = `${panel.x[0]} ${signed(main.at, Number.isInteger(main.at) ? 0 : 2)}: ` +
        same.reverse().map(({ name, value, error }) => value === null ? `${name}: estimated error above the limit` : `${name} ${signed(value, 4)}${error > 5e-5 ? ` ± ${error.toFixed(4)}` : ""}`).join(", ");
      return;
    }
    const values = numbers(panel.cells[frame]);
    let index, where;
    if (panel.kind === "device") {
      const [x0, y0, stepX, stepY] = panel.grid, column = Math.round((x - x0) / stepX), row = Math.round((y - y0) / stepY);
      index = panel.positions.findIndex(([i, j]) => i === column && j === row);
      if (index < 0) return forget();
      where = place(panel.x, index);
    } else {
      const column = Math.floor(across * panel.x[3]), row = Math.floor((1 - down) * panel.y[3]);
      if (column < 0 || row < 0 || column >= panel.x[3] || row >= panel.y[3]) return forget();
      index = row * panel.x[3] + column;
      where = `${place(panel.x, column)}, ${place(panel.y, row)}`;
    }
    read.textContent = `${where}: ${values[index] === -32768 ? "estimated error above the limit" : `${panel.quantity} = ${signed(values[index] / 32767 * panel.limit, 4)}`}`;
  }
  function forget() { last = null; read.textContent = ""; }

  // The same with the arrow keys: one cell of a map, one point of a curve or one qubit further
  function step(number, key) {
    const panel = panels[number], [left, top, width, height] = panel.box;
    const [across, up] = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[key];
    let [i, j] = keys[number] || [0, 0];
    if (panel.kind === "map") {
      [i, j] = [Math.min(Math.max(i + across, 0), panel.x[3] - 1), Math.min(Math.max(j + up, 0), panel.y[3] - 1)];
      report(number, left + (i + 0.5) / panel.x[3] * width, top + (1 - (j + 0.5) / panel.y[3]) * height);
    } else if (panel.kind === "device") {
      i = Math.min(Math.max(i + across + up, 0), panel.positions.length - 1);
      report(number, panel.grid[0] + panel.positions[i][0] * panel.grid[2], panel.grid[1] + panel.positions[i][1] * panel.grid[3]);
    } else {
      const points = panel.series.find(series => series.main).x, [low, high] = panel.range;
      i = Math.min(Math.max(i + across + up, 0), points.length - 1);
      report(number, left + (points[i] - low) / (high - low) * width, top + height / 2);
    }
    keys[number] = [i, j];
  }
  const keys = {};

  drawn.forEach((element, number) => {
    const at = event => {
      const box = element.querySelector("svg").getBoundingClientRect();
      report(number, (event.clientX - box.left) / box.width, (event.clientY - box.top) / box.height);
    };
    element.addEventListener("pointermove", at);
    element.addEventListener("pointerdown", at);
    element.addEventListener("keydown", event => { if (event.key.startsWith("Arrow")) { event.preventDefault(); step(number, event.key); } });
    element.addEventListener("pointerleave", event => { if (event.pointerType === "mouse") forget(); });
  });
  slider.addEventListener("input", show);
  show();
})();
