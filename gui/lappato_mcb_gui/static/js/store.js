// ╔═════════════════════════════════════════════════════════════════════════════
// ║ SCRIPT    gui/lappato_mcb_gui/static/js/store.js
// ║ FUNCTION  Shared front-end state: cached read-only lookups (health,
// ║           catalogue, manifests, sources) and preferences kept in
// ║           localStorage (theme, last domain, last project folder).
// ╚═════════════════════════════════════════════════════════════════════════════
import * as api from "./api.js";
import { setHome } from "./dom.js";

// *****************************************************************************
// ** CACHED LOOKUPS (fetched once per page load)
// *****************************************************************************
const cache = new Map();

function once(key, loader) {
  if (!cache.has(key)) cache.set(key, loader().catch((exc) => { cache.delete(key); throw exc; }));
  return cache.get(key);
}

export const getHealth = () => once("health", async () => {
  const health = await api.health();
  setHome(health.home);
  return health;
});
export const getCatalogue = () => once("catalogue", api.catalogue);
export const getManifests = () => once("manifests", async () => (await api.run("list_manifests")).manifests);
export const getSources = () => once("sources", async () => (await api.run("list_sources")).sources);

// *****************************************************************************
// ** PREFERENCES
// *****************************************************************************
const PREFIX = "lappato_mcb_gui.";

export const prefs = {
  get(key, fallback) {
    try {
      const raw = localStorage.getItem(PREFIX + key);
      return raw === null ? fallback : JSON.parse(raw);
    } catch {
      return fallback;
    }
  },
  set(key, value) {
    try {
      localStorage.setItem(PREFIX + key, JSON.stringify(value));
    } catch {
      /* storage disabled: preferences are optional */
    }
  },
};
