/* The overview: one time slider plays the pictures of all examples together. */
(function () {
  "use strict";
  const G = window.Gallery, canvases = [...document.querySelectorAll("canvas[data-scene]")], controls = document.querySelector("#clock .ctl");
  G.titles();
  const moments = [...Array(121).keys()].map(i => i / 120);
  const draw = u => canvases.forEach(c => window.scenes[c.dataset.scene](c.getContext("2d"), u));
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const time = G.slider(controls, "Time in all examples", moments, still ? 60 : 0, u => `${Math.round(100 * u)} %`, draw);
  G.player(controls, time, 7);
  draw(time.value);
  if (!still) controls.querySelector("button.go").click();
})();
