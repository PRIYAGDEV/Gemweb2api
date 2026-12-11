/* Gemini Web2API — Connect Account (popup logic)
 *
 * Reads the Gemini session cookies from this browser and POSTs them
 * to the user's own local gemini-web2api server. Full cookie values are
 * never displayed, logged, or stored by this extension — only masked
 * previews returned by the server are shown.
 */

/* Cross-browser shim: Firefox MV3 exposes the promise-based `browser.*`
 * namespace; Chrome (and other Chromium browsers) expose `chrome.*`,
 * which in MV3 also returns a promise when called without a callback.
 * Prefer `browser` when it is present, otherwise use `chrome`, and use
 * the `ext` alias for every extension-API call below so the same file
 * works in both. `storageGet`/`storageSet` additionally accept the
 * old callback style: if a call returns no promise, they re-issue it
 * with a callback (reads/writes are idempotent, so the retry is safe).
 * `cookies.getAll` and `tabs.create` are awaited directly — both
 * return promises in Firefox and in Chromium MV3, and must be called
 * exactly once (a second `tabs.create` would open a second tab).
 */
const ext = (typeof browser !== "undefined" && browser.cookies) ? browser : chrome;

function storageGet(area, keys) {
  const result = ext.storage[area].get(keys);
  if (result && typeof result.then === "function") return result;
  return new Promise((resolve) => ext.storage[area].get(keys, resolve));
}

function storageSet(area, items) {
  const result = ext.storage[area].set(items);
  if (result && typeof result.then === "function") return result;
  return new Promise((resolve) => ext.storage[area].set(items, resolve));
}

/* Only TWO cookies are required. Modern Google sessions often have
 * no SID/HSID/APISID at all. Live lesson (2026-12-11): a Brave Pro
 * session worked with SSID + SAPISID + __Secure-1PSID, but replaying
 * the whole modern stack got HTTP 302 from Gemini. So this extension
 * reads the proven minimal set plus first-party extras ONLY (the
 * server tries minimal first, extras as fallback), and never reads
 * host-only __Host-* login cookies or third-party __Secure-3P*
 * cookies, which a browser would not send to gemini.google.com.
 * NID/preference cookies are never read either. Keep in step with
 * capture_cookies.py (MINIMAL_COOKIES / SESSION_COOKIES). */
const CORE_COOKIES = ["__Secure-1PSID", "SAPISID"];
const LEGACY_COOKIES = ["SID", "HSID", "SSID", "APISID"];
const SESSION_COOKIES = [
  "SID", "HSID", "SSID", "APISID", "SAPISID", "SIDCC",
  "__Secure-1PSID", "__Secure-1PSIDTS", "__Secure-1PSIDCC",
  "__Secure-1PAPISID",
];
const DEFAULT_SERVER = "http://localhost:8081";
const DEFAULT_LABEL = (typeof browser !== "undefined" && browser.cookies)
  ? "Firefox extension"
  : "Chrome extension";

const connectBtn = document.getElementById("connectBtn");
const openDashBtn = document.getElementById("openDashBtn");
const statusEl = document.getElementById("status");
const serverInput = document.getElementById("serverUrl");
const adminKeyInput = document.getElementById("adminKey");
const labelInput = document.getElementById("labelInput");
const accountIndexEl = document.getElementById("accountIndex");
const openGeminiBtn = document.getElementById("openGeminiBtn");

function showStatus(kind, html) {
  statusEl.className = kind;
  statusEl.innerHTML = html;
}

function hideStatus() {
  statusEl.className = "";
  statusEl.innerHTML = "";
}

/** Escape text for safe insertion into innerHTML. */
function esc(text) {
  return String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/** Normalise the server address (strip trailing slashes). */
function normaliseServer(raw) {
  let url = (raw || "").trim().replace(/\/+$/, "");
  if (!url) return DEFAULT_SERVER;
  if (!/^https?:\/\//i.test(url)) url = "http://" + url;
  return url;
}

/** Load the saved gateway URL and admin key into the fields. */
storageGet("sync", ["serverUrl"]).then((res) => {
  serverInput.value = res.serverUrl || DEFAULT_SERVER;
});
storageGet("local", ["adminKey"]).then((res) => {
  if (res.adminKey) adminKeyInput.value = res.adminKey;
});

serverInput.addEventListener("change", () => {
  storageSet("sync", { serverUrl: normaliseServer(serverInput.value) });
});

adminKeyInput.addEventListener("change", () => {
  storageSet("local", { adminKey: adminKeyInput.value.trim() });
});

openDashBtn.addEventListener("click", () => {
  const base = normaliseServer(serverInput.value);
  ext.tabs.create({ url: base + "/dashboard" });
});

/* Collect the Gemini session cookies this browser actually has.
 * Three queries, because one domain filter misses things: the cookies
 * that would be sent to gemini.google.com itself (the truest view),
 * everything under google.com (the .google.com __Secure- stack and
 * host-only google.com cookies), and gemini.google.com again for
 * browsers whose domain matching is picky. When a name exists on
 * several hosts the .google.com session cookie always wins (it is
 * the one Gemini sees); accounts.google.com never counts. */
function cookieRank(c) {
  const domain = c.domain || "";
  if (domain === ".google.com") return 0;
  if (domain === "gemini.google.com" || domain === ".gemini.google.com") return 1;
  if (domain === "google.com") return 2;
  if (domain === "accounts.google.com") return 99;
  return 5;
}

async function readGeminiCookies() {
  const best = new Map(); // name -> {rank, value}
  const queries = [
    { url: "https://gemini.google.com/" },
    { domain: "google.com" },
    { domain: "gemini.google.com" },
  ];
  for (const query of queries) {
    let cookies = [];
    try { cookies = await ext.cookies.getAll(query); } catch (e) { continue; }
    for (const c of cookies || []) {
      if (!SESSION_COOKIES.includes(c.name) || !c.value) continue;
      const rank = cookieRank(c);
      if (rank >= 99) continue;
      if (!best.has(c.name) || rank < best.get(c.name).rank) {
        best.set(c.name, { rank, value: c.value });
      }
    }
  }
  const found = new Map();
  for (const [name, entry] of best) found.set(name, entry.value);
  return found;
}

/* Google cookies are shared across every account signed in to one
 * browser profile; /u/N/ in the tab URL is what selects among them.
 * Pass that index to the server so it can use /u/N/ + X-Goog-AuthUser
 * upstream. Default account (no /u/, or /u/0/) sends nothing. */
async function currentTabAccount() {
  try {
    const tabs = await ext.tabs.query({ active: true, currentWindow: true });
    const url = (tabs && tabs[0] && tabs[0].url) || "";
    const m = url.match(/^https:\/\/gemini\.google\.com\/(?:u\/(\d+)\/)?/);
    if (m) return { isGemini: true, index: m[1] ? Number(m[1]) : 0 };
  } catch (e) { /* no tab access */ }
  return { isGemini: false, index: 0 };
}

async function currentAuthUser() {
  const tab = await currentTabAccount();
  return tab.isGemini && tab.index > 0 ? String(tab.index) : "";
}

/* Show WHICH account Import will record, before the click. Only the
 * index from the tab URL is used: reading names/emails would need a
 * content script or Google's undocumented ListAccounts format, and
 * the index is the part the gateway actually routes on. The avatar
 * in the Gemini tab shows the human name. */
async function showCurrentAccount() {
  if (!accountIndexEl) return;
  const tab = await currentTabAccount();
  accountIndexEl.textContent = !tab.isGemini
    ? "This tab is not Gemini — open Gemini, pick the account, then Import."
    : tab.index === 0
      ? "This tab: Default account (auth user 0)"
      : "This tab: Account " + tab.index + " (auth user " + tab.index +
        ", /u/" + tab.index + "/)";
  if (labelInput && !labelInput.value && tab.isGemini) {
    labelInput.placeholder = tab.index === 0
      ? "e.g. Main account (default)"
      : "e.g. Account " + tab.index;
  }
}
showCurrentAccount();

if (openGeminiBtn) {
  openGeminiBtn.addEventListener("click", () => {
    ext.tabs.create({ url: "https://gemini.google.com/app" });
  });
}

connectBtn.addEventListener("click", async () => {
  connectBtn.disabled = true;
  openDashBtn.style.display = "none";

  try {
    /* Order matters: admin key FIRST, then the gateway address, then
     * cookies. An empty admin key used to hide behind a cookie error,
     * which sent people debugging the wrong thing. */
    const adminKey = adminKeyInput.value.trim();
    if (!adminKey) {
      showStatus(
        "err",
        "Enter your admin key first — it is printed in the server " +
          "window at startup (a dashboard client API key will not work)."
      );
      adminKeyInput.focus();
      return;
    }
    const base = normaliseServer(serverInput.value);
    let parsedBase = null;
    try { parsedBase = new URL(base); } catch (e) { /* handled below */ }
    if (!parsedBase || !/^https?:$/.test(parsedBase.protocol)) {
      showStatus(
        "err",
        "That gateway address does not look like a URL: <code>" + esc(base) +
          "</code>.<br>It should be your local server, e.g. " +
          "<code>http://localhost:8081</code>."
      );
      serverInput.focus();
      return;
    }
    const label = labelInput.value.trim() || DEFAULT_LABEL;
    storageSet("sync", { serverUrl: base });
    storageSet("local", { adminKey });

    showStatus("info", "Reading your Gemini cookies…");
    const cookies = await readGeminiCookies();
    const missing = CORE_COOKIES.filter((name) => !cookies.has(name));
    const foundNames = SESSION_COOKIES.filter((name) => cookies.has(name));

    if (cookies.size === 0) {
      showStatus(
        "err",
        "You don't look signed in to Gemini in this browser.<br>" +
          "Open <a href=\"https://gemini.google.com\" target=\"_blank\">gemini.google.com</a>, " +
          "sign in with your Google account, then try again."
      );
      return;
    }
    if (missing.length > 0) {
      showStatus(
        "err",
        "Core Gemini cookies are missing: <code>" + esc(missing.join(", ")) +
          "</code> (found: <code>" + esc(foundNames.join(", ") || "none") +
          "</code>).<br>Only <code>__Secure-1PSID</code> and <code>SAPISID</code> " +
          "are required. Open gemini.google.com, sign in (or sign out and " +
          "back in), then try Import again."
      );
      return;
    }

    /* Modern sessions often have no SID/HSID/APISID. That is fine —
     * say so, and let the server's live check decide. */
    const modernSession = ["SID", "HSID", "APISID"].some((name) => !cookies.has(name));
    const cookieString = foundNames
      .map((name) => name + "=" + cookies.get(name))
      .join("; ");

    const authUser = await currentAuthUser();
    showStatus("info", "Sending account to your local server…");
    let resp;
    try {
      resp = await fetch(base + "/admin/capture-cookies", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Authorization": "Bearer " + adminKey,
        },
        body: JSON.stringify({
          cookie: cookieString,
          label,
          source: "extension",
          auth_user: authUser || undefined,
        }),
      });
    } catch (e) {
      showStatus(
        "err",
        "Can't reach the server at <code>" + esc(base) + "</code>.<br>" +
          "Start it first with <code>run.bat</code> (Windows) or <code>./run.sh</code> in the project folder, " +
          "then try again. If it runs on another port, update the server " +
          "address above."
      );
      return;
    }

    let data = null;
    try { data = await resp.json(); } catch (e) { /* non-JSON body */ }

    if (!resp.ok) {
      // The server's error shape is {"error": {"message": "..."}};
      // accept that as well as flat `detail` / `error` / `message` strings.
      const errField = data && data.error;
      const detail = (data && (data.detail ||
        (typeof errField === "string" ? errField : errField && errField.message) ||
        data.message)) || "";
      if (resp.status === 409) {
        showStatus(
          "err",
          "This account is already connected to the server (HTTP 409)." +
            (detail ? "<br>" + esc(detail) : "") +
            "<br>Check the account list on the dashboard — no need to import it again."
        );
        return;
      }
      if (resp.status === 401 || resp.status === 403) {
        showStatus(
          "err",
          "The server rejected the admin key (HTTP " + resp.status + ")." +
            "<br>Use the admin key printed in the server window at startup " +
            "— dashboard client API keys do not unlock /admin."
        );
        return;
      }
      showStatus(
        "err",
        "The server refused the cookies (HTTP " + resp.status + ")." +
          (detail ? "<br>" + esc(detail) : "") +
          "<br>Refresh gemini.google.com in this browser, check the " +
          "account showing is the one you want, then try again."
      );
      return;
    }

    // Success: only ever show the server's masked preview, never cookie values.
    // Accept the target shape {label, masked} and the nested shape
    // {account: {label, cookie_preview}}.
    const account = (data && data.account) || {};
    const savedLabel = (data && data.label) || account.label || label;
    const masked = (data && data.masked) || (data && data.cookie_preview)
      || account.cookie_preview || "";
    showStatus(
      "ok",
      (data && data.already_exists ? "Already connected — cookies refreshed: <strong>" : "Account connected: <strong>") + esc(savedLabel) + "</strong>" +
        (masked ? "<br><code>" + esc(masked) + "</code>" : "") +
        (modernSession
          ? "<br>Modern Google session detected (no old SID/HSID/APISID " +
            "cookies — that is normal now)."
          : "") +
        (authUser
          ? "<br>Google account /u/" + esc(authUser) + "/ recorded as " +
            "its own gateway account — same browser, no new profile."
          : "<br>Default account (auth user 0) recorded.") +
        (data && data.shared_accounts_refreshed
          ? "<br>Shared cookies also refreshed for " +
            esc(data.shared_accounts_refreshed) +
            " other account(s) from this browser."
          : "") +
        "<br>To add another account: switch account in Gemini " +
        "(top-right avatar), then Import again." +
        "<br>It's now available in the server's account list."
    );
    openDashBtn.style.display = "block";
  } finally {
    connectBtn.disabled = false;
  }
});
