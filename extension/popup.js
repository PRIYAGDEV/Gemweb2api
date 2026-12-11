/* Gemini Web2API — Connect Account (popup logic)
 *
 * Reads the six Gemini session cookies from this browser and POSTs them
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

const REQUIRED_COOKIES = ["SID", "HSID", "SSID", "APISID", "SAPISID", "__Secure-1PSID"];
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

/** Collect Gemini cookies from .google.com, falling back to gemini.google.com. */
async function readGeminiCookies() {
  const found = new Map();
  for (const domain of [".google.com", "gemini.google.com"]) {
    const cookies = await ext.cookies.getAll({ domain });
    for (const c of cookies) {
      if (REQUIRED_COOKIES.includes(c.name) && !found.has(c.name)) {
        found.set(c.name, c.value);
      }
    }
  }
  return found;
}

connectBtn.addEventListener("click", async () => {
  connectBtn.disabled = true;
  openDashBtn.style.display = "none";
  showStatus("info", "Reading your Gemini cookies…");

  try {
    const cookies = await readGeminiCookies();
    const missing = REQUIRED_COOKIES.filter((name) => !cookies.has(name));

    if (missing.length === REQUIRED_COOKIES.length) {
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
        "Some Gemini cookies are missing: <code>" +
          esc(missing.join(", ")) +
          "</code>.<br>Try signing out and back in at gemini.google.com, " +
          "then try again."
      );
      return;
    }

    const cookieString = REQUIRED_COOKIES.map(
      (name) => name + "=" + cookies.get(name)
    ).join("; ");

    const base = normaliseServer(serverInput.value);
    const adminKey = adminKeyInput.value.trim();
    const label = labelInput.value.trim() || DEFAULT_LABEL;
    storageSet("sync", { serverUrl: base });
    storageSet("local", { adminKey });

    if (!adminKey) {
      showStatus(
        "err",
        "Enter your admin key first — it is printed in the server " +
          "window at startup (a dashboard client API key will not work)."
      );
      return;
    }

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
          "<br>Try signing out and back in at gemini.google.com, then try again."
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
      (data && data.already_exists ? "Already connected (nothing duplicated): <strong>" : "Account connected: <strong>") + esc(savedLabel) + "</strong>" +
        (masked ? "<br><code>" + esc(masked) + "</code>" : "") +
        "<br>It's now available in the server's account list."
    );
    openDashBtn.style.display = "block";
  } finally {
    connectBtn.disabled = false;
  }
});
