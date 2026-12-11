# Gemini Web2API — Connect Account (browser extension)

One-click way to connect your signed-in Gemini account to your local
gemini-web2api server. No manual cookie copying from DevTools.
Works in Chrome, Brave, Edge, Opera, and Firefox (Manifest V3, plain
HTML/JS, no build step).

## Get the extension

1. Start the server first, in the project folder: **`run.bat` on
   Windows** (double-click it), `./run.sh` on Linux/macOS. It runs at
   `http://localhost:8081` and prints your **admin key** in that window —
   you will need it below.
2. Open the dashboard at `http://localhost:8081/dashboard`, go to
   **Accounts**, and click **Download extension**
   (`GET /admin/extension.zip`). Unzip the downloaded file — the files
   are at the zip root, so the unzipped folder itself is what you load
   below. Icons are included: if a text-only clone is missing
   `extension/icons/*.png`, the server generates valid PNG icons into the
   zip and adds the manifest icon references, without modifying your
   project folder. (Loading the repo's `extension/` folder directly also
   works; its on-disk manifest simply has no icon references.)

## Install

| Browser | Steps |
|---|---|
| Chrome | `chrome://extensions` → turn on **Developer mode** (top right) → **Load unpacked** → select the unzipped folder. |
| Brave | `brave://extensions` → **Developer mode** → **Load unpacked** → select the unzipped folder. |
| Edge | `edge://extensions` → **Developer mode** → **Load unpacked** → select the unzipped folder. |
| Opera | `opera://extensions` → **Developer mode** → **Load unpacked** → select the unzipped folder. |
| Firefox | `about:debugging` → **This Firefox** → **Load Temporary Add-on…** → select `manifest.json` inside the unzipped folder. |

Firefox note: a temporary add-on is removed when Firefox restarts.
For a permanent install the add-on must be signed (distributed via
addons.mozilla.org, or self-signed through Mozilla's signing flow);
there is no permanent unsigned install in release Firefox. The same
code works in both cases — only the install method differs.

## Use

1. Sign in at [gemini.google.com](https://gemini.google.com) in the
   same browser profile you installed the extension in.
2. Click the extension icon in the toolbar.
3. Enter the **Gateway URL** (default `http://localhost:8081`),
   your **Admin key** — the one **printed in the server window at
   startup** (`sk-gemini` until you change it, if you started from the
   example config). A dashboard-created client API key will *not* work:
   `/admin/*` accepts only the admin key. Add an optional **Label**.
4. Click **Import**. On success, click **Open dashboard** — the
   account is now in the server's account list and will be used for
   Pro routing / load balancing.

The gateway URL is saved (synced) and the admin key is saved locally
in the browser, so you only enter them once.

**Ports:** when you download the extension from the dashboard, the server
adapts the zipped manifest's loopback `host_permissions` to the port it is
actually using, so non-8081 local servers work without a manual edit. The
checked-in `extension/manifest.json` covers 8081; if you load that folder
directly for another port or a non-loopback host, add that exact origin to
`host_permissions` and reload the extension. Re-importing an account that
is already connected is safe: the server de-duplicates by account and
the popup says so.

## How it works

- The popup reads the Gemini session cookies your browser actually has
  via the browser. Only `__Secure-1PSID` and `SAPISID` are required —
  modern Google sessions (seen live in Brave) often have no
  `SID`/`HSID`/`APISID` at all. The server validates the proven minimal set first (core + `SSID`/legacy when present); first-party extras (`__Secure-1PSIDTS/CC`, `__Secure-1PAPISID`, `SIDCC`) are only a fallback, and host-only `__Host-*` / third-party `__Secure-3P*` cookies are never sent to Gemini — replaying that whole stack got HTTP 302 live for a session that worked minimal. The popup shows which account the current tab is (Default account, or Account N for `gemini.google.com/u/N/`) and records that index (`auth_user`). Cookies are shared across accounts in one browser profile and the index is what tells them apart, so several accounts in one profile need no fresh profiles: switch account in Gemini (top-right avatar), then Import again, once per account. Re-importing any of them refreshes the shared cookies for all of them. `NID` and other
  preference/ad cookies are never read. The admin key and gateway address are checked before
  cookies, and the server's live signed-in check is the judge. It reads
  them via the browser
  `cookies` API and POSTs them to your own local server at
  `POST /admin/capture-cookies` with
  `Authorization: Bearer <admin key>` (see `CONTRACT.md`).
- Cookies go only to the gateway URL you entered — keep it your own
  local server; the manifest only permits localhost/127.0.0.1:8081
  unless you edit it.
  The extension never logs or displays full cookie values — only the
  masked preview returned by the server is shown.
- The same `popup.js` runs in Chromium and Firefox: a small shim at
  the top picks the promise-based `browser.*` namespace in Firefox
  and `chrome.*` in Chromium, and normalises `storage` calls that
  still use callbacks. The manifest carries Firefox's
  `browser_specific_settings.gecko` (id
  `gemini-web2api-connect@example.com`, minimum version 109.0).

## Troubleshooting

| Problem | Fix |
|---|---|
| "Can't reach the server" | Start it with `run.bat` (Windows) or `./run.sh` first; check the Gateway URL matches, and for a non-8081 port, download the extension from that running dashboard so its manifest is adapted automatically. |
| "You don't look signed in" | Open gemini.google.com in this browser profile and sign in, then try again. |
| "Some cookies are missing" | Sign out and back in at gemini.google.com, then retry. |
| "The server rejected the admin key" (401/403) | Use the admin key printed in the server window at startup — dashboard client API keys do not unlock `/admin/*`. 403 can also be the server's `ip_allowlist`. |
| "The server refused the cookies" | The cookies may be expired — sign in again at gemini.google.com and retry. If it persists, the server may need updating (see `CONTRACT.md`). |
| "Already connected — cookies refreshed" | Success, not an error — the server recognised the account, stored the newest cookies, and healed the other accounts from this browser. (The popup also understands a 409 from older servers.) |
| Wrong account imported | The popup header shows the tab's account index before you click; the avatar in the Gemini tab shows who that is. Switch account, check the `/u/N/` URL, Import again. |
| CORS / origin error in the browser console | The server must answer the `OPTIONS` preflight and send `Access-Control-Allow-Origin` on the `POST` response for `chrome-extension://` / `moz-extension://` origins (see `CONTRACT.md`). `curl` will not show this — it only appears in a real browser. |

## Limits

- No live browser test has been run for this extension — there is
  no real browser on the machine it was built on. The manifest was
  validated as JSON, `popup.js` passed `node --check`, and every
  element id the script uses was checked against `popup.html`.
  Install and click through in a real browser before treating the
  flow as verified, in each browser you ship for.
- Firefox temporary add-ons disappear on restart unless signed (see
  Install above).
