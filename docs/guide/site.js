"use strict";
const $ = (query, inside = document) => inside.querySelector(query), $$ = (query, inside = document) => [...inside.querySelectorAll(query)];
const root = document.documentElement;

// Light and dark
const theme = $("#theme");
const showTheme = () => theme.setAttribute("aria-pressed", root.dataset.theme === "dark");
theme.addEventListener("click", () => {
  root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
  try { localStorage.setItem("theme", root.dataset.theme); } catch {}
  showTheme();
});
showTheme();

// The menu on a narrow window
const menu = $("#menu"), sidebar = $("#sidebar");
const openMenu = open => {
  sidebar.classList.toggle("open", open);
  menu.setAttribute("aria-expanded", open);
  document.body.style.overflow = open ? "hidden" : "";
};
menu.addEventListener("click", () => openMenu(!sidebar.classList.contains("open")));
sidebar.addEventListener("click", event => { if (event.target.closest("a")) openMenu(false); });
matchMedia("(min-width: 861px)").addEventListener("change", event => { if (event.matches) openMenu(false); });

// Copying
function copyWith(button, text) {
  const name = button.textContent;
  let back = 0;
  button.addEventListener("click", () => {
    const written = navigator.clipboard ? navigator.clipboard.writeText(text()) : Promise.reject();       // there is none without https
    written.then(() => { button.textContent = "Copied"; }, () => { button.textContent = "Select and copy"; });
    clearTimeout(back);
    back = setTimeout(() => { button.textContent = name; }, 1600);
  });
}
for (const block of $$("pre[data-copy]")) {
  const frame = Object.assign(document.createElement("div"), { className: "copied" });
  const button = Object.assign(document.createElement("button"), { type: "button", className: "small", textContent: "Copy" });
  block.replaceWith(frame);
  frame.append(block, button);
  frame.style.marginBottom = getComputedStyle(block).marginBottom;
  block.style.marginBottom = 0;
  copyWith(button, () => block.textContent);
}
$$("[data-copies]").forEach(button => copyWith(button, () => $(`#${button.dataset.copies}`).textContent));

// Page or text
for (const button of $$("[data-view]")) button.addEventListener("click", () => showView(button.dataset.view));
function showView(view) {
  const heads = $("#page .head") || $(".head"), text = view === "text";
  $$("[data-view]").forEach(button => button.setAttribute("aria-pressed", button.dataset.view === view));
  [...$("#page").children].forEach(part => { if (part !== heads) part.classList.toggle("away", text); });
  $("#text").hidden = !text;
  if ($(".toc")) $(".toc").style.visibility = text ? "hidden" : "";
}
function leaveText(hash) {
  if ($("#text").hidden) return;
  showView("page");
  document.getElementById(hash.slice(1))?.scrollIntoView();
}
addEventListener("hashchange", () => leaveText(location.hash));
document.addEventListener("click", event => {                    // also a link to the section that the address already names
  const link = event.target.closest("a[href*='#']");
  if (link && link.pathname === location.pathname) leaveText(link.hash);
});

// Search
const field = $("#search"), found = $("#found");
let chosen = -1;
function lookUp() {
  const words = field.value.toLowerCase().split(/\s+/).filter(Boolean);
  const hits = !words.length ? [] : SEARCH.map(([title, where, address, more], order) => {
    const name = title.toLowerCase(), all = `${name} ${where} ${more}`.toLowerCase();
    if (!words.every(word => all.includes(word))) return null;
    const near = words.every(word => name.startsWith(word)) ? 0 : words.every(word => name.includes(word)) ? 1 : 2;
    return { title, where, address, rank: near * 1e4 + order };
  }).filter(Boolean).sort((a, b) => a.rank - b.rank).slice(0, 12);
  found.replaceChildren(...hits.map(({ title, where, address }, number) => {
    const item = document.createElement("li"), link = Object.assign(document.createElement("a"), { href: address, tabIndex: -1 });
    link.append(title, Object.assign(document.createElement("small"), { textContent: where }));
    Object.assign(item, { id: `hit${number}`, role: "option" });
    item.append(link);
    return item;
  }));
  if (words.length && !hits.length) found.append(Object.assign(document.createElement("li"), { className: "nothing", textContent: "Nothing found" }));
  $("#hits").textContent = !words.length ? "" : hits.length ? `${hits.length} result${hits.length > 1 ? "s" : ""}` : "Nothing found";
  openResults(words.length > 0);
  choose(hits.length ? 0 : -1);
}
function openResults(open) {
  found.hidden = !open;
  field.setAttribute("aria-expanded", open);
  if (!open) choose(-1);
}
function choose(number) {
  chosen = number;
  $$("[role=option]", found).forEach((item, i) => item.setAttribute("aria-selected", i === number));
  number < 0 ? field.removeAttribute("aria-activedescendant") : field.setAttribute("aria-activedescendant", `hit${number}`);
  if (number >= 0) $(`#hit${number}`).scrollIntoView({ block: "nearest" });
}
field.addEventListener("input", lookUp);
field.addEventListener("focus", () => field.value && lookUp());
field.addEventListener("keydown", event => {
  const count = $$("[role=option]", found).length, step = { ArrowDown: 1, ArrowUp: -1 }[event.key];
  if (step && count) { event.preventDefault(); choose((chosen + step + count) % count); }
  if (event.key === "Enter" && chosen >= 0 && !found.hidden) { $(`#hit${chosen} a`).click(); openResults(false); field.blur(); }
  if (event.key === "Escape") { openResults(false); field.blur(); }
});
found.addEventListener("click", () => openResults(false));
$(".search").addEventListener("focusout", event => { if (!$(".search").contains(event.relatedTarget)) setTimeout(() => openResults(false), 150); });
document.addEventListener("pointerdown", event => { if (!event.target.closest(".search")) openResults(false); });
document.addEventListener("keydown", event => {
  if (event.key === "Escape") { openMenu(false); openResults(false); }
  if (event.key !== "/" || event.metaKey || event.ctrlKey || event.altKey || /INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName)) return;
  event.preventDefault();
  field.focus();
});

// On this page: the section that is being read
const entries = $$(".toc a").map(link => ({ link, place: document.getElementById(link.hash.slice(1)) })).filter(({ place }) => place);
if (entries.length) {
  const follow = () => {
    const end = innerHeight + scrollY >= root.scrollHeight - 4;
    const passed = entries.filter(({ place }) => place.getBoundingClientRect().top < 130);
    const here = end && entries.at(-1).place.getBoundingClientRect().top < innerHeight ? entries.at(-1) : passed.at(-1);
    entries.forEach(entry => entry.link.classList.toggle("here", entry === here));
  };
  addEventListener("scroll", follow, { passive: true });
  follow();
}

// Home: the filters
const filters = $(".filters");
if (filters) {
  const cards = $$(".card"), selects = $$("select", filters), clear = $("[type=reset]", filters);
  const pick = () => {
    const wanted = selects.filter(select => select.value);
    const fits = cards.map(card => wanted.filter(select => card.dataset[select.dataset.key] === select.value).length), best = Math.max(...fits);
    cards.forEach((card, i) => { card.hidden = fits[i] < best; });
    $$(".level, .group").forEach(part => { part.hidden = !$(".card:not([hidden])", part); });
    const count = fits.filter(fit => fit === best).length;
    $("output", filters).textContent = best < wanted.length && best ? "No example has all of this. Showing the closest." : best < wanted.length ? "No example has this." :
      `${count} example${count > 1 ? "s" : ""}`;
    clear.hidden = !wanted.length;
  };
  filters.addEventListener("change", pick);
  filters.addEventListener("reset", () => setTimeout(pick));
  filters.addEventListener("submit", event => event.preventDefault());
  pick();
}

// Example: the program with one of its changes, and the lines behind a number
const version = $("#version");
if (version) {
  const pick = () => $$("[data-version]").forEach(part => { part.hidden = part.dataset.version !== version.value; });
  const follow = () => {                                        // an address such as #c2L37 names line 37 of the second change
    const change = location.hash.match(/^#c(\d+)L\d+$/);
    if (change) version.value = change[1];
    pick();
    if (change) document.getElementById(location.hash.slice(1))?.scrollIntoView({ block: "center" });
  };
  version.addEventListener("change", pick);
  addEventListener("hashchange", follow);
  follow();
  for (const button of $$("[data-show]")) button.addEventListener("click", () => {
    version.value = button.dataset.show;
    pick();
    const line = $(".program:not([hidden]) ins");
    line.scrollIntoView({ block: "center" });
    version.focus({ preventScroll: true });
  });
  copyWith($("#copy-program"), () => $$(".program:not([hidden]) :is(span, ins)").map(line => line.textContent).join("").trimEnd() + "\n");
  for (const link of $$(".output a[data-to]")) {
    const [, mark, first] = link.hash.match(/^#(c?\d*)L(\d+)$/), lines = [];
    for (let number = +first; number <= +link.dataset.to; number++) lines.push(document.getElementById(`${mark}L${number}`));
    const light = on => () => lines.forEach(line => line.classList.toggle("here", on));
    for (const [event, on] of [["pointerenter", true], ["focus", true], ["pointerleave", false], ["blur", false]]) link.addEventListener(event, light(on));
  }
}
