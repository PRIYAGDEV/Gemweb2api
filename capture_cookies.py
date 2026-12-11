#!/usr/bin/env python3
"""Automatic Gemini cookie capture from a local Chromium browser.

Reads the signed-in Google session out of Chrome / Edge / Brave profile
directories so you don't have to copy cookies out of DevTools by hand.

Only TWO cookies are required: ``__Secure-1PSID`` and ``SAPISID``.
Modern Google sessions (seen live in Brave, Dec 2026) often have no
SID/HSID/APISID at all — the old six-cookie checklist rejected a
perfectly signed-in Pro account. Legacy cookies are included when
present, modern session cookies (__Secure-1PSIDTS, __Secure-1PSIDCC,
__Secure-3PSID, SIDCC, ...) are collected too, and the live signed-in
check against gemini.google.com is the judge, not a checklist.

How it works
------------
1. Finds every browser profile (``Default``, ``Profile *``) under the
   standard Chrome / Edge / Brave user-data directories on Windows,
   macOS and Linux.
2. Copies each profile's locked ``Cookies`` SQLite database to a temp
   file first — the live file is never opened, so the browser can stay
   running — and reads the known Gemini session cookies for
   ``.google.com`` / ``google.com`` / ``gemini.google.com`` (plus the
   host-only ``__Host-`` login cookies on ``accounts.google.com``).
3. Decrypts Chrome's ``v10`` cookie values with pure-Python AES
   (standard library only — no ``openssl``, no pip packages):

   * Windows — the profile key in ``Local State`` (``os_crypt.encrypted_key``)
     is DPAPI-unwrapped with ``ctypes`` / ``CryptUnprotectData``, then the
     value is AES-GCM decrypted (tag verified).
   * macOS — the Chrome Safe Storage password comes from the Keychain via
     the ``security`` CLI, the key is PBKDF2-derived (``saltysalt``, 1001
     iterations), then AES-GCM (AES-CBC fallback for older profiles).
   * Linux — the key comes from ``Local State`` (``os_crypt.encrypted_key``),
     then AES-GCM; if that fails, the legacy AES-128-CBC scheme
     (PBKDF2 ``"peanuts"``, 1 iteration) is tried.

4. Validates each complete set with a lightweight GET of
   ``https://gemini.google.com/app`` and reports whether the page loads
   as signed-in (the ``SNlM0e`` XSRF token is only present when signed
   in).

If decryption is unavailable on a machine, the result says exactly why
(no Keychain entry, no ``Local State`` key, wrong key, …) instead of
failing silently. The only external tool ever needed is the macOS
``security`` CLI (for the Keychain password); Windows uses ``ctypes``,
everything else is pure Python.

Security notes
--------------
* Cookie values are never written to logs. Summaries and API responses
  only ever show a masked preview (first 6 chars of the SAPISID).
* The full cookie string is printed by the standalone CLI only so you
  can paste it yourself, and is stored by ``--write`` / the server
  endpoint in the same ``data/accounts.json`` (0600) the manual
  dashboard add uses.
* Only works when this runs on the same machine as the signed-in
  browser, with a Google account signed in to Chrome / Edge / Brave.

Usage:
    python3 capture_cookies.py               # scan all browsers/profiles
    python3 capture_cookies.py --write       # also add the best account
    python3 capture_cookies.py --browser Chrome --no-validate
    python3 capture_cookies.py --json        # machine-readable summary

This module is also imported by gemini_web2api_extended.py, which
exposes it as POST /admin/capture-cookies (dashboard button:
"Capture cookies automatically").
"""

import argparse
import base64
import hashlib
import json
import os
import platform
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request

# The two cookies a Gemini session cannot work without. Everything
# else is optional and included when present: legacy SID/HSID/SSID/
# APISID (modern profiles often lack the first three), and the modern
# __Secure-/SIDCC session stack Google sets on .google.com today, plus
# the host-only __Host- login cookies when a profile has them. NID and
# other preference/advertising cookies are deliberately NOT collected.
CORE_COOKIES = ("__Secure-1PSID", "SAPISID")
LEGACY_COOKIES = ("SID", "HSID", "SSID", "APISID")
MODERN_COOKIES = (
    "__Secure-1PSIDTS", "__Secure-1PSIDCC", "__Secure-1PAPISID",
    "__Secure-3PSID", "__Secure-3PSIDTS", "__Secure-3PSIDCC",
    "__Secure-3PAPISID", "SIDCC", "__Host-1PLSID", "__Host-3PLSID",
)
# Canonical order for the stored cookie string (stable, all present).
SESSION_COOKIES = (
    "SID", "HSID", "SSID", "APISID", "SAPISID", "SIDCC",
    "__Secure-1PSID", "__Secure-1PSIDTS", "__Secure-1PSIDCC",
    "__Secure-1PAPISID", "__Secure-3PSID", "__Secure-3PSIDTS",
    "__Secure-3PSIDCC", "__Secure-3PAPISID",
    "__Host-1PLSID", "__Host-3PLSID",
)
# Backwards-compatible name: what is REQUIRED is now just the core.
REQUIRED_COOKIES = CORE_COOKIES
COOKIE_HOSTS = (".google.com", "google.com", ".gemini.google.com",
                "gemini.google.com", "accounts.google.com")
# When the same name exists on several hosts, the .google.com session
# cookie is the one Gemini sees; __Host- cookies are host-only by
# definition, so their own host wins for them.
_HOST_PREFERENCE = {".google.com": 0, "gemini.google.com": 1,
                    ".gemini.google.com": 1, "google.com": 2,
                    "accounts.google.com": 3}
GEMINI_APP_URL = "https://gemini.google.com/app"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"


class CaptureError(Exception):
    """A capture step failed for a specific, reportable reason."""


# ---------------------------------------------------------------------------
# Cookie-string helpers (also used by the tests)
# ---------------------------------------------------------------------------

def build_cookie_string(values):
    """Canonical cookie string: known session cookies only, stable
    order, every one that is present (core + legacy + modern)."""
    return "; ".join("%s=%s" % (name, values[name])
                     for name in SESSION_COOKIES if values.get(name))


def cookie_identity(cookie_str):
    """Stable dedup identity for a session, as a hash (never a value).

    SAPISID when present, else __Secure-1PSID. Returns None when the
    string has neither core cookie.
    """
    pairs = parse_cookie_string(cookie_str or "")
    for name in ("SAPISID", "__Secure-1PSID"):
        if pairs.get(name):
            return "%s:%s" % (name, hashlib.sha256(
                pairs[name].encode("utf-8")).hexdigest())
    return None


def parse_cookie_string(cookie_str):
    """Parse a cookie string (or the project's JSON form) into a dict."""
    if not cookie_str:
        return {}
    text = cookie_str.strip()
    if text.startswith("{"):
        try:
            data = json.loads(text)
        except ValueError:
            return {}
        return parse_cookie_string(data.get("cookie", "") or "")
    pairs = {}
    for part in text.split(";"):
        part = part.strip()
        if "=" in part:
            name, value = part.split("=", 1)
            pairs[name.strip()] = value.strip()
    return pairs


def mask_cookie_string(cookie_str):
    """Masked preview — same shape as the server's _mask_cookie."""
    if not cookie_str:
        return ""
    pairs = parse_cookie_string(cookie_str)
    sapisid = pairs.get("SAPISID", "")
    if sapisid:
        return "SAPISID %s… (%d chars)" % (sapisid[:6], len(cookie_str))
    return "set (%d chars)" % len(cookie_str)


# ---------------------------------------------------------------------------
# Browser profile discovery
# ---------------------------------------------------------------------------

def _user_data_dirs():
    """(browser, user-data-dir) candidates for this OS."""
    system = platform.system()
    home = os.path.expanduser("~")
    if system == "Windows":
        base = os.environ.get("LOCALAPPDATA") or os.path.join(home, "AppData", "Local")
        return [
            ("Chrome", os.path.join(base, "Google", "Chrome", "User Data")),
            ("Edge", os.path.join(base, "Microsoft", "Edge", "User Data")),
            ("Brave", os.path.join(base, "BraveSoftware", "Brave-Browser", "User Data")),
        ]
    if system == "Darwin":
        base = os.path.join(home, "Library", "Application Support")
        return [
            ("Chrome", os.path.join(base, "Google", "Chrome")),
            ("Edge", os.path.join(base, "Microsoft Edge")),
            ("Brave", os.path.join(base, "BraveSoftware", "Brave-Browser")),
        ]
    # Linux and anything else: XDG-style config dirs.
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(home, ".config")
    return [
        ("Chrome", os.path.join(base, "google-chrome")),
        ("Chrome", os.path.join(base, "chromium")),
        ("Edge", os.path.join(base, "microsoft-edge")),
        ("Brave", os.path.join(base, "BraveSoftware", "Brave-Browser")),
    ]


def find_browser_profiles():
    """All browser profiles on this machine.

    Returns a list of dicts: browser, profile (e.g. "Default"),
    profile_dir, cookies_db, local_state. Profiles whose Cookies DB
    does not exist are skipped.
    """
    profiles = []
    for browser, user_data_dir in _user_data_dirs():
        if not os.path.isdir(user_data_dir):
            continue
        try:
            entries = os.listdir(user_data_dir)
        except OSError:
            continue
        for entry in sorted(entries):
            if entry != "Default" and not entry.startswith("Profile "):
                continue
            profile_dir = os.path.join(user_data_dir, entry)
            cookies_db = os.path.join(profile_dir, "Cookies")
            if not os.path.isfile(cookies_db):
                continue
            profiles.append({
                "browser": browser,
                "profile": entry,
                "user_data_dir": user_data_dir,
                "profile_dir": profile_dir,
                "cookies_db": cookies_db,
                "local_state": os.path.join(user_data_dir, "Local State"),
            })
    return profiles


# ---------------------------------------------------------------------------
# Decryption helpers
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Pure-Python AES (the stdlib has no AES) + GCM / CBC modes.
#
# S-box is generated from the GF(2^8) definition rather than pasted as a
# table, so there is nothing to mistype. Verified against the FIPS-197
# vector and the NIST GCM test vectors (see test_smoke.py).
# ---------------------------------------------------------------------------

def _gf_mul(a, b):
    """Multiply in GF(2^8), polynomial x^8+x^4+x^3+x+1 (0x11b)."""
    p = 0
    for _ in range(8):
        if b & 1:
            p ^= a
        hi = a & 0x80
        a = (a << 1) & 0xFF
        if hi:
            a ^= 0x1B
        b >>= 1
    return p


def _gf_pow(a, e):
    result = 1
    while e:
        if e & 1:
            result = _gf_mul(result, a)
        a = _gf_mul(a, a)
        e >>= 1
    return result


def _rotl8(x, n):
    return ((x << n) | (x >> (8 - n))) & 0xFF


def _sbox_byte(x):
    inv = 0 if x == 0 else _gf_pow(x, 254)
    return inv ^ _rotl8(inv, 1) ^ _rotl8(inv, 2) ^ _rotl8(inv, 3) ^ _rotl8(inv, 4) ^ 0x63


_SBOX = [_sbox_byte(i) for i in range(256)]
_INV_SBOX = [0] * 256
for _i, _v in enumerate(_SBOX):
    _INV_SBOX[_v] = _i
_RCON = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36]


def _expand_key(key):
    nk = len(key) // 4
    nr = nk + 6
    w = [list(key[4 * i:4 * i + 4]) for i in range(nk)]
    for i in range(nk, 4 * (nr + 1)):
        temp = list(w[i - 1])
        if i % nk == 0:
            temp = [_SBOX[temp[1]] ^ _RCON[i // nk - 1], _SBOX[temp[2]],
                    _SBOX[temp[3]], _SBOX[temp[0]]]
        elif nk > 6 and i % nk == 4:
            temp = [_SBOX[b] for b in temp]
        w.append([w[i - nk][j] ^ temp[j] for j in range(4)])
    return w, nr


def _add_round_key(state, w, rnd):
    for col in range(4):
        for row in range(4):
            state[4 * col + row] ^= w[rnd * 4 + col][row]


def _sub_bytes(state, inv=False):
    box = _INV_SBOX if inv else _SBOX
    for i in range(16):
        state[i] = box[state[i]]


def _shift_rows(state, inv=False):
    old = list(state)
    for row in range(4):
        for col in range(4):
            if inv:
                state[4 * col + row] = old[4 * ((col - row) % 4) + row]
            else:
                state[4 * col + row] = old[4 * ((col + row) % 4) + row]


def _mix_columns(state, inv=False):
    for col in range(4):
        a = state[4 * col:4 * col + 4]
        if inv:
            state[4 * col + 0] = (_gf_mul(a[0], 14) ^ _gf_mul(a[1], 11)
                                  ^ _gf_mul(a[2], 13) ^ _gf_mul(a[3], 9))
            state[4 * col + 1] = (_gf_mul(a[0], 9) ^ _gf_mul(a[1], 14)
                                  ^ _gf_mul(a[2], 11) ^ _gf_mul(a[3], 13))
            state[4 * col + 2] = (_gf_mul(a[0], 13) ^ _gf_mul(a[1], 9)
                                  ^ _gf_mul(a[2], 14) ^ _gf_mul(a[3], 11))
            state[4 * col + 3] = (_gf_mul(a[0], 11) ^ _gf_mul(a[1], 13)
                                  ^ _gf_mul(a[2], 9) ^ _gf_mul(a[3], 14))
        else:
            state[4 * col + 0] = _gf_mul(a[0], 2) ^ _gf_mul(a[1], 3) ^ a[2] ^ a[3]
            state[4 * col + 1] = a[0] ^ _gf_mul(a[1], 2) ^ _gf_mul(a[2], 3) ^ a[3]
            state[4 * col + 2] = a[0] ^ a[1] ^ _gf_mul(a[2], 2) ^ _gf_mul(a[3], 3)
            state[4 * col + 3] = _gf_mul(a[0], 3) ^ a[1] ^ a[2] ^ _gf_mul(a[3], 2)


def _aes_encrypt_block(key, block):
    w, nr = _expand_key(key)
    state = list(block)
    _add_round_key(state, w, 0)
    for rnd in range(1, nr):
        _sub_bytes(state)
        _shift_rows(state)
        _mix_columns(state)
        _add_round_key(state, w, rnd)
    _sub_bytes(state)
    _shift_rows(state)
    _add_round_key(state, w, nr)
    return bytes(state)


def _aes_decrypt_block(key, block):
    w, nr = _expand_key(key)
    state = list(block)
    _add_round_key(state, w, nr)
    for rnd in range(nr - 1, 0, -1):
        _shift_rows(state, inv=True)
        _sub_bytes(state, inv=True)
        _add_round_key(state, w, rnd)
        _mix_columns(state, inv=True)
    _shift_rows(state, inv=True)
    _sub_bytes(state, inv=True)
    _add_round_key(state, w, 0)
    return bytes(state)


def _gf128_mul(x, y):
    """Multiply in GF(2^128), polynomial x^128+x^7+x^2+x+1 (GCM field)."""
    z, v = 0, y
    for i in range(128):
        if (x >> (127 - i)) & 1:
            z ^= v
        if v & 1:
            v = (v >> 1) ^ 0xE1000000000000000000000000000000
        else:
            v >>= 1
    return z


def _ghash(h, data):
    y = 0
    for i in range(0, len(data), 16):
        block = data[i:i + 16].ljust(16, b"\0")
        y = _gf128_mul(y ^ int.from_bytes(block, "big"), h)
    return y


def _aes_gcm_decrypt(key, nonce, ciphertext, tag):
    """AES-GCM decrypt with tag verification. Raises CaptureError."""
    if len(nonce) != 12:
        raise CaptureError("GCM nonce is %d bytes, expected 12" % len(nonce))
    if len(tag) != 16:
        raise CaptureError("GCM tag is %d bytes, expected 16" % len(tag))
    h = int.from_bytes(_aes_encrypt_block(key, b"\0" * 16), "big")
    j0 = nonce + b"\0\0\0\x01"
    plain = bytearray()
    counter = int.from_bytes(j0, "big")
    for i in range(0, len(ciphertext), 16):
        counter += 1
        keystream = _aes_encrypt_block(key, counter.to_bytes(16, "big"))
        chunk = ciphertext[i:i + 16]
        plain += bytes(a ^ b for a, b in zip(chunk, keystream))
    padded = ciphertext + b"\0" * ((16 - len(ciphertext) % 16) % 16)
    lengths = (0).to_bytes(8, "big") + (len(ciphertext) * 8).to_bytes(8, "big")
    s = _ghash(h, padded + lengths)
    expected = bytes(a ^ b for a, b in zip(_aes_encrypt_block(key, j0),
                                           s.to_bytes(16, "big")))
    if expected != tag:
        raise CaptureError("GCM tag mismatch — wrong key for this profile")
    return bytes(plain)


def _aes_cbc_decrypt(key, iv, ciphertext):
    """AES-CBC decrypt with PKCS#7 unpadding. Raises CaptureError."""
    if len(ciphertext) % 16 != 0 or not ciphertext:
        raise CaptureError("CBC ciphertext is not a whole number of blocks")
    plain = bytearray()
    prev = iv
    for i in range(0, len(ciphertext), 16):
        block = ciphertext[i:i + 16]
        decrypted = _aes_decrypt_block(key, block)
        plain += bytes(a ^ b for a, b in zip(decrypted, prev))
        prev = block
    pad = plain[-1]
    if not 1 <= pad <= 16 or plain[-pad:] != bytes([pad]) * pad:
        raise CaptureError("CBC padding invalid — wrong key for this profile")
    return bytes(plain[:-pad])


def _dpapi_decrypt(blob):
    """Unprotect a DPAPI blob (Windows only) via ctypes."""
    if platform.system() != "Windows":
        raise CaptureError("DPAPI decryption is only available on Windows")
    import ctypes
    from ctypes import wintypes

    class DATA_BLOB(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD),
                    ("pbData", ctypes.POINTER(ctypes.c_char))]

    def _blob(data):
        b = DATA_BLOB()
        b.cbData = len(data)
        b.pbData = ctypes.cast(ctypes.create_string_buffer(data, len(data)),
                               ctypes.POINTER(ctypes.c_char))
        return b

    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    in_blob = _blob(blob)
    out_blob = DATA_BLOB()
    ok = crypt32.CryptUnprotectData(
        ctypes.byref(in_blob), None, None, None, None, 0,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise CaptureError("CryptUnprotectData failed (wrong Windows user?)")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def _macos_safe_storage_password():
    """Chrome Safe Storage password from the macOS Keychain."""
    for account in ("Chrome", "Chromium"):
        try:
            proc = subprocess.run(
                ["security", "find-generic-password", "-w",
                 "-s", "Chrome Safe Storage", "-a", account],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise CaptureError("failed to run security CLI: %s" % exc)
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip().decode("utf-8", "replace")
    raise CaptureError(
        'no "Chrome Safe Storage" entry in the macOS Keychain — '
        "sign in to Chrome once, or approve the Keychain prompt")


def _local_state_key(local_state_path):
    """The profile encryption key from Local State (os_crypt.encrypted_key).

    Returns the raw key bytes, DPAPI-unwrapped on Windows. Raises
    CaptureError with the reason when it cannot be obtained.
    """
    if not os.path.isfile(local_state_path):
        raise CaptureError("Local State file not found: %s" % local_state_path)
    try:
        with open(local_state_path, "r", encoding="utf-8") as f:
            state = json.load(f)
    except (ValueError, OSError) as exc:
        raise CaptureError("cannot read Local State: %s" % exc)
    encoded = ((state.get("os_crypt") or {}).get("encrypted_key") or "")
    if not encoded:
        raise CaptureError("no os_crypt.encrypted_key in Local State")
    try:
        raw = base64.b64decode(encoded)
    except (ValueError, base64.binascii.Error):
        raise CaptureError("os_crypt.encrypted_key is not valid base64")
    if raw.startswith(b"DPAPI"):
        return _dpapi_decrypt(raw[5:])
    return raw


def _decrypt_value(encrypted, profile):
    """Decrypt one Chrome cookie value; returns the plaintext string.

    ``encrypted`` is the raw bytes from the Cookies DB. Plaintext values
    (no v10/v11 prefix) are returned as-is. Raises CaptureError with a
    specific reason when decryption is impossible on this machine.
    """
    if not encrypted:
        return ""
    if not encrypted.startswith((b"v10", b"v11")):
        return encrypted.decode("utf-8", "replace")
    if encrypted.startswith(b"v11"):
        raise CaptureError(
            "v11-encrypted cookie (macOS keychain item) — not supported")
    system = platform.system()
    nonce, body = encrypted[3:15], encrypted[15:]
    ciphertext, tag = body[:-16], body[-16:]
    errors = []
    if system == "Darwin":
        # Key: PBKDF2 over the Keychain Safe Storage password.
        password = _macos_safe_storage_password()
        key = hashlib.pbkdf2_hmac("sha1", password.encode("utf-8"),
                                  b"saltysalt", 1001, dklen=16)
        try:
            return _aes_gcm_decrypt(key, nonce, ciphertext, tag).decode("utf-8", "replace")
        except CaptureError as exc:
            errors.append("GCM: %s" % exc)
        # Older macOS profiles used AES-CBC with the same derived key.
        try:
            return _aes_cbc_decrypt(key, b" " * 16, encrypted[3:]).decode("utf-8", "replace")
        except CaptureError as exc:
            errors.append("CBC: %s" % exc)
        raise CaptureError("macOS decryption failed (%s)" % "; ".join(errors))
    if system == "Windows":
        key = _local_state_key(profile["local_state"])
        return _aes_gcm_decrypt(key, nonce, ciphertext, tag).decode("utf-8", "replace")
    # Linux: Local State key first, legacy "peanuts" CBC as fallback.
    try:
        key = _local_state_key(profile["local_state"])
        return _aes_gcm_decrypt(key, nonce, ciphertext, tag).decode("utf-8", "replace")
    except CaptureError as exc:
        errors.append("GCM with Local State key: %s" % exc)
    legacy_key = hashlib.pbkdf2_hmac("sha1", b"peanuts", b"saltysalt", 1, dklen=16)
    try:
        return _aes_cbc_decrypt(legacy_key, b" " * 16, encrypted[3:]).decode("utf-8", "replace")
    except CaptureError as exc:
        errors.append("legacy CBC: %s" % exc)
    raise CaptureError("Linux decryption failed (%s)" % "; ".join(errors))


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------

def read_profile_cookies(profile):
    """Read + decrypt the known Gemini session cookies from one profile.

    Returns (values_dict, diagnostics_list). The profile's live Cookies
    DB is copied to a temp file first and never opened directly.
    """
    values, diagnostics = {}, []
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(prefix="gw2a-cookies-", suffix=".db")
        os.close(fd)
        shutil.copyfile(profile["cookies_db"], tmp_path)
        conn = sqlite3.connect("file:%s?mode=ro" % tmp_path, uri=True)
        try:
            rows = conn.execute(
                "SELECT host_key, name, encrypted_value FROM cookies"
            ).fetchall()
        finally:
            conn.close()
    except (OSError, sqlite3.Error) as exc:
        diagnostics.append("cannot read Cookies DB: %s" % exc)
        return values, diagnostics
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    candidates = {}
    for host, name, encrypted in rows:
        if name not in SESSION_COOKIES or host not in COOKIE_HOSTS:
            continue
        if name.startswith("__Host-"):
            # Host-only login cookies: only meaningful from their own
            # host, never from a dotted parent domain.
            if host.startswith("."):
                continue
            rank = 0
        elif host == "accounts.google.com":
            continue  # the .google.com session is the one Gemini sees
        else:
            rank = _HOST_PREFERENCE.get(host, 9)
        if name not in candidates or rank < candidates[name][0]:
            candidates[name] = (rank, encrypted)
    for name, (_rank, encrypted) in candidates.items():
        if encrypted is None:
            diagnostics.append("%s: empty value in DB" % name)
            continue
        try:
            value = _decrypt_value(bytes(encrypted), profile)
        except CaptureError as exc:
            diagnostics.append("%s: %s" % (name, exc))
            continue
        if value:
            values[name] = value
    return values, diagnostics


def validate_cookie_string(cookie_str, timeout=15):
    """Lightweight signed-in check against gemini.google.com.

    Returns (validated, detail): validated is True when the app page
    loads with the signed-in XSRF token (``SNlM0e``), False when it
    loads as signed-out, and None when the check itself could not run
    (no network, …). Never logs or returns cookie values.
    """
    req = urllib.request.Request(
        GEMINI_APP_URL,
        headers={"Cookie": cookie_str, "User-Agent": USER_AGENT},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
            status = resp.status
    except urllib.error.HTTPError as exc:
        return False, "gemini.google.com returned HTTP %d" % exc.code
    except (urllib.error.URLError, OSError) as exc:
        return None, "validation request failed: %s" % exc
    if status != 200:
        return False, "gemini.google.com returned HTTP %d" % status
    if "SNlM0e" in body:
        return True, "app page loaded as signed-in"
    names = [n for n in SESSION_COOKIES if parse_cookie_string(cookie_str).get(n)]
    return False, ("app page loaded but no signed-in session found "
                   "(cookie names sent: %s)" % (", ".join(names) or "none"))


def capture_all(validate=True, browsers=None):
    """Capture from every browser profile on this machine.

    Returns a list of result dicts (one per profile that has a Cookies
    DB). Each result has: browser, profile, path, found, missing,
    cookie (full string, or None — internal only, never log it),
    validated (True/False/None), validation_detail, error.
    """
    results = []
    for profile in find_browser_profiles():
        if browsers and profile["browser"] not in browsers:
            continue
        result = {
            "browser": profile["browser"],
            "profile": profile["profile"],
            "path": profile["profile_dir"],
            "found": [],
            "missing": list(CORE_COOKIES),
            "cookie": None,
            "validated": None,
            "validation_detail": "",
            "error": None,
        }
        values, diagnostics = read_profile_cookies(profile)
        result["found"] = [n for n in SESSION_COOKIES if n in values]
        # Only the CORE can be "missing": a modern session without
        # SID/HSID/APISID is complete, and validation decides the rest.
        result["missing"] = [n for n in CORE_COOKIES if n not in values]
        if diagnostics:
            result["error"] = "; ".join(diagnostics)
        if not result["missing"]:
            result["cookie"] = build_cookie_string(values)
            if validate:
                validated, detail = validate_cookie_string(result["cookie"])
                result["validated"] = validated
                result["validation_detail"] = detail
            else:
                result["validation_detail"] = "validation skipped"
        results.append(result)
    return results


def public_result(result):
    """A result safe to return via the API (no cookie values)."""
    return {
        "browser": result["browser"],
        "profile": result["profile"],
        "path": result["path"],
        "found": result["found"],
        "missing": result["missing"],
        "validated": result["validated"],
        "validation_detail": result["validation_detail"],
        "error": result["error"],
    }


# ---------------------------------------------------------------------------
# Standalone CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Capture Gemini cookies from the local browser automatically.")
    parser.add_argument("--browser", action="append",
                        help="only scan this browser (Chrome, Edge, Brave); repeatable")
    parser.add_argument("--no-validate", action="store_true",
                        help="skip the signed-in check against gemini.google.com")
    parser.add_argument("--write", action="store_true",
                        help="add the best captured account to data/accounts.json")
    parser.add_argument("--json", action="store_true",
                        help="print machine-readable results (masked previews only)")
    args = parser.parse_args(argv)

    results = capture_all(validate=not args.no_validate,
                          browsers=args.browser)
    if args.json:
        print(json.dumps([public_result(r) for r in results], indent=2))
    else:
        if not results:
            print("No browser profiles with a Cookies database were found.")
            print("Make sure Chrome, Edge or Brave is installed and you are")
            print("signed in to a Google account in it, then try again.")
        for r in results:
            print("%s / %s" % (r["browser"], r["profile"]))
            print("  profile: %s" % r["path"])
            print("  found:   %s" % (", ".join(r["found"]) or "none"))
            if r["missing"]:
                print("  missing: %s" % ", ".join(r["missing"]))
            if r["error"]:
                print("  note:    %s" % r["error"])
            if r["cookie"]:
                print("  cookies: %s" % mask_cookie_string(r["cookie"]))
                print("  signed-in check: %s — %s" % (
                    {True: "yes", False: "no", None: "unknown"}.get(r["validated"]),
                    r["validation_detail"]))
    complete = [r for r in results if r["cookie"]]
    if not complete:
        return 1
    # Best candidate: validated first, then any complete set.
    complete.sort(key=lambda r: (r["validated"] is not True, r["validated"] is None))
    best = complete[0]
    if not args.json:
        print()
        print("Cookie string (%s / %s):" % (best["browser"], best["profile"]))
        print(best["cookie"])
    if args.write:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import gemini_web2api_extended as gw
        label = "%s (%s)" % (best["browser"], best["profile"])
        account = gw.add_account(label, cookie=best["cookie"])
        print("Added account %s (%s) — %s" % (
            account["label"], account["id"], account["cookie_preview"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
