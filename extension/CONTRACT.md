# Server contract for the extension

The extension (`popup.js`) talks to exactly one server endpoint. The
server must implement it as specified below, or the extension's
Import flow cannot work.

> Status: implemented. The server's extension mode requires only the two
> CORE cookies (`__Secure-1PSID` + `SAPISID` — modern Google sessions
> often have no SID/HSID/APISID), canonicalises known session cookies,
> live-checks them (unless `validate: false`), de-duplicates by SAPISID
> (or a `__Secure-1PSID` hash), and returns the shapes below (201 new, 200 already connected,
> 400 incomplete, 422 validation failed). Covered by the smoke tests
> against the real handler; a live browser click-through is still the
> one unverified step.

## Endpoint

```
POST /admin/capture-cookies
Content-Type: application/json
Authorization: Bearer <admin key>
```

**Authentication is required.** The admin key is the one printed in
the server window at startup (dashboard client API keys do not unlock
`/admin/*`), pasted into the popup's
**Admin key** field. The popup sends it as
`Authorization: Bearer <admin key>` on every request. Requests
without a valid admin key are rejected with HTTP 401 (see below).
There is no unauthenticated mode for this endpoint — the earlier
"No authentication header is required" statement was wrong and has
been removed.

## Request body

```json
{
  "cookie": "SSID=...; SAPISID=...; SIDCC=...; __Secure-1PSID=...; __Secure-1PSIDTS=...",
  "label": "Chrome extension",
  "source": "extension"
}
```

- `cookie` (string, required): minimal session cookies plus
  first-party extras when present (SID, HSID, SSID, APISID, SAPISID,
  SIDCC, `__Secure-1PSID`, `__Secure-1PSIDTS`, `__Secure-1PSIDCC`,
  `__Secure-1PAPISID`). `__Host-*` and `__Secure-3P*` are never sent.
  Only `__Secure-1PSID` and `SAPISID` are required. The server
  validates minimal first, 1P extras as fallback, stores exactly
  the set that validated, and rejects a missing core with HTTP 400
  naming cookie NAMES only.
- `auth_user` (string, optional): Google account index from a
  `gemini.google.com/u/N/` tab (omitted for the default account).
  Dedup is by session identity + auth_user.
- `label` (string, optional): human-readable name for the account in
  the dashboard. Defaults to `"Chrome extension"` in Chromium
  browsers and `"Firefox extension"` in Firefox when omitted.
- `source` (string, optional): `"extension"` for requests from this
  extension (vs `"script"` / `"manual"` from other capture paths).
  The server may store it for display; it must not affect behaviour.

## Success response (HTTP 201 new account, 200 already connected)

```json
{
  "ok": true,
  "account_id": "acc_01...",
  "label": "Chrome extension",
  "masked": "SID=AbC…xYz",
  "validated": true,
  "already_exists": false,
  "account": { "id": "acc_01...", "label": "Chrome extension", "cookie_preview": "SAPISID AbCdef… (412 chars)" }
}
```

- `ok` (boolean): `true`.
- `account_id` (string): the new (or existing, on dedupe) account's
  id in the server's account store.
- `label` (string): the label stored for the account (echo of the
  request label unless the server renamed it, e.g. on collision).
- `masked` (string): a masked preview of the cookies for display,
  e.g. first 3 + last 3 characters of one value with the middle
  replaced by `…`. The extension displays this verbatim — it must
  never contain a full cookie value. (The extension also accepts the
  field name `cookie_preview` as a fallback, and a nested
  `account: {label, cookie_preview}` shape.)
- `validated` (boolean, optional): `true` if the server verified the
  cookies against Gemini Web; `false`/absent if it stored them
  without a live check.
- `refreshed` / `shared_accounts_refreshed` / `auth_user`: a repeat
  import stores the newest cookie set (never a no-op) and propagates
  it to every stored account with the same session identity — the
  other `/u/N/` accounts of that browser profile.

Side effect: the account is added to the server's multi-account store
(same storage/permissions as a manually added account, e.g.
`data/accounts.json` with 0600) and becomes eligible for rotation /
Pro routing.

### Dedupe on repeat import

Importing the same account again must not create unbounded
duplicates. The server dedupes on the account identity (e.g. the
`SAPISID` value): a repeat import returns HTTP 200 with the
existing account in the success shape above (`ok: true`, the
existing `account_id`, cookies refreshed and shared-cookie
siblings healed), or HTTP 409 (see below). Either way, one account
per session identity + `auth_user` index, no matter how many times
Import is clicked — several indexes of one profile are several
accounts, by design.

## Error responses

The extension reads the detail from `detail`, or from `error`
(either a string, or the server's `{"error": {"message": "..."}}`
object — the `message` inside it), or from `message`. The server
should return JSON in one of these shapes:

```json
{ "ok": false, "detail": "human-readable reason" }
```
```json
{ "error": { "message": "human-readable reason", "type": "unauthorized", "code": "unauthorized" } }
```

| HTTP status | Meaning | Extension behaviour |
|---|---|---|
| 400 | Cookie string missing, incomplete, or unparseable | Shows "server refused the cookies" + the detail text |
| 401 / 403 | Missing, wrong, or revoked admin key — or cookies rejected by Gemini Web during validation | Shows "server rejected the admin key" (401/403) or "server refused the cookies" + the detail text |
| 409 | Account already exists and was not updated | Shows "already connected" + the detail text (returning 200 with the existing account instead is preferred) |
| 422 | Cookies complete but the live signed-in check failed | Shows "server refused the cookies" + detail |
| 500 | Server-side failure | Shows "server refused the cookies" + the detail text |

If the server is not running at all, `fetch()` throws and the
extension shows its own "Can't reach the server — start it with
`run.bat` / `./run.sh` first" message (no server response involved).

## CORS

The popup runs on an extension origin (`chrome-extension://…` in
Chromium, `moz-extension://…` in Firefox), so the server must
accept cross-origin requests from those origins on
`/admin/capture-cookies`:

- Answer the preflight `OPTIONS` request with `204` and
  `Access-Control-Allow-Origin` reflecting the requesting extension
  origin (or `*`), `Access-Control-Allow-Headers: Content-Type,
  Authorization, x-api-key`, and
  `Access-Control-Allow-Methods: GET, POST, OPTIONS`.
- Send the same `Access-Control-Allow-Origin` header on the actual
  `POST` response as well — a preflight-only header is not enough;
  without it on the response the browser blocks the call even when
  the server is running.

This is the most likely integration gotcha — verify it in a real
browser (see README.md), not just with `curl`, which does not
enforce CORS.

## Notes / limits

- The extension POSTs to the server address stored in
  `chrome.storage.sync` / `browser.storage.sync` (default
  `http://localhost:8081`). The gateway URL is configurable in the
  popup; `host_permissions` in `manifest.json` cover
  `http://localhost:8081/*` and `http://127.0.0.1:8081/*` plus
  `https://gemini.google.com/*` and `https://*.google.com/*`. A
  gateway on a different host/port needs a matching manifest entry.
- Cookie names/values are case-sensitive as sent by Google. The server
  should parse the `cookie` string on `"; "` boundaries and trim
  whitespace.
- The extension does not retry. A failed click requires the user to
  click again.
- Full cookie values are never displayed, logged, or stored by the
  extension — only the masked preview returned by the server is shown.
