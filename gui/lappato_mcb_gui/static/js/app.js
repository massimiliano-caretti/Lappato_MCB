// ╔═════════════════════════════════════════════════════════════════════════════
// ║ SCRIPT    gui/lappato_mcb_gui/static/js/app.js
// ║ FUNCTION  Entry point: navigation, hash router (one view at a time, with
// ║           cleanup on leave), theme switch and the status pills.
// ╚═════════════════════════════════════════════════════════════════════════════
import { h, icon, clear, fmt } from "./dom.js";
import { errorBox } from "./components.js";
import { getHealth, prefs } from "./store.js";
import overview from "./views/overview.js";
import audit from "./views/audit.js";
import results from "./views/results.js";
import manifests from "./views/manifests.js";
import evidence from "./views/evidence.js";
import literature from "./views/literature.js";
import toolkit from "./views/toolkit.js";
import configuration from "./views/configuration.js";
import consoleView from "./views/console.js";
import activity from "./views/activity.js";

// *****************************************************************************
// ** ROUTES
// ** Each view: {id, label, title, subtitle, render(root) -> cleanup?}.
// *****************************************************************************
const GROUPS = [
  ["Audit", [overview, audit, results]],
  ["Knowledge", [manifests, evidence, literature, toolkit]],
  ["System", [configuration, consoleView, activity]],
];
const VIEWS = new Map(GROUPS.flatMap(([, views]) => views.map((v) => [v.id, v])));
let cleanup = null;

function buildNav() {
  const nav = document.getElementById("nav");
  for (const [group, views] of GROUPS) {
    nav.append(h("div", { class: "nav-group" }, group));
    for (const view of views) nav.append(h("a", { href: `#/${view.id}`, dataset: { view: view.id } }, icon(view.id), view.label));
  }
}

function currentRoute() {
  const [id, ...rest] = location.hash.replace(/^#\/?/, "").split("/");
  return { id: VIEWS.has(id) ? id : "overview", param: rest.map(decodeURIComponent).join("/") };
}

let navigation = 0;  // increases on every route change; a slower, older render is discarded

async function route() {
  const { id, param } = currentRoute();
  const view = VIEWS.get(id);
  const token = ++navigation;
  if (typeof cleanup === "function") cleanup();
  cleanup = null;
  document.querySelectorAll("#nav a").forEach((a) => a.classList.toggle("active", a.dataset.view === id));
  document.getElementById("view-title").textContent = view.title;
  document.getElementById("view-sub").textContent = view.subtitle;
  document.title = `${view.label} · LAPPATO_MCB`;
  const frame = clear(document.getElementById("view"));
  frame.style.animation = "none";
  void frame.offsetWidth; // restart the entry animation
  frame.style.animation = "";
  // each render gets its own container: a render still loading when the user
  // navigates away keeps appending into a detached node, not into the new view
  const root = h("div", {});
  frame.append(root);
  let done = null;
  try {
    done = await view.render(root, param);
  } catch (exc) {
    root.append(errorBox(exc));
  }
  if (token !== navigation) {
    if (typeof done === "function") done();
    return;
  }
  cleanup = done;
}

// *****************************************************************************
// ** THEME
// *****************************************************************************
const THEMES = ["auto", "light", "dark"];

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  const button = clear(document.getElementById("theme-toggle"));
  const dark = theme === "dark" || (theme === "auto" && matchMedia("(prefers-color-scheme: dark)").matches);
  button.append(icon(dark ? "moon" : "sun"));
  button.title = `Theme: ${theme} (click to change)`;
}

function setupTheme() {
  applyTheme(prefs.get("theme", "auto"));
  document.getElementById("theme-toggle").addEventListener("click", () => {
    const next = THEMES[(THEMES.indexOf(prefs.get("theme", "auto")) + 1) % THEMES.length];
    prefs.set("theme", next);
    applyTheme(next);
  });
}

// *****************************************************************************
// ** STATUS
// *****************************************************************************
async function setupStatus() {
  const mode = document.getElementById("mode-pill");
  const root = document.getElementById("root-pill");
  try {
    const health = await getHealth();
    mode.className = `pill ${health.default_offline ? "ok" : "accent"}`;
    clear(mode).append(h("span", { class: "dot" }), health.default_offline ? "offline by default" : "online by default");
    mode.title = health.default_offline
      ? "Operations replay the local corpus unless you switch 'offline' off."
      : `Literature operations query: ${health.sources.join(", ")}.`;
    root.textContent = fmt.path(health.root);
    root.title = `Sandbox root: ${health.root}`;
    document.getElementById("sidebar-foot").append(
      h("div", {}, `library ${health.library_version} · gui ${health.gui_version}`),
      h("div", {}, `Python ${health.python}`));
  } catch (exc) {
    mode.className = "pill bad";
    clear(mode).append(h("span", { class: "dot" }), "server unreachable");
  }
}

buildNav();
setupTheme();
window.addEventListener("hashchange", route);
setupStatus().then(route); // health first: views format paths with it
