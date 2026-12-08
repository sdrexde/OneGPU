"""Shared-secret token (for API/MCP clients) and dashboard login (username/password).

Both live in the data directory and are created on first start:
  - token            random API/MCP token (or set ONEGPU_TOKEN)
  - credentials.json PBKDF2 hash of the dashboard password
  - initial_password.txt  the generated first password (delete it after logging in)
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
from pathlib import Path

DEFAULT_USERNAME = "admin"


class Auth:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.token = os.environ.get("ONEGPU_TOKEN") or self._load_or_create_token()
        self._creds_file = data_dir / "credentials.json"
        self._load_credentials()

    # ---- token -----------------------------------------------------------
    def _load_or_create_token(self) -> str:
        f = self.data_dir / "token"
        if f.is_file():
            return f.read_text().strip()
        tok = secrets.token_urlsafe(24)
        f.write_text(tok)
        f.chmod(0o600)
        return tok

    def check_token(self, supplied: str | None) -> bool:
        return bool(supplied) and hmac.compare_digest(supplied, self.token)

    # ---- dashboard login -------------------------------------------------
    @staticmethod
    def _hash(password: str, salt: bytes) -> str:
        return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000).hex()

    def _save(self, creds: dict) -> None:
        self._creds_file.write_text(json.dumps(creds))
        self._creds_file.chmod(0o600)

    def _load_credentials(self) -> dict:
        if not self._creds_file.is_file():
            password = secrets.token_urlsafe(9)
            salt = os.urandom(16)
            self._save({"username": DEFAULT_USERNAME, "salt": salt.hex(),
                        "password_hash": self._hash(password, salt)})
            pw_file = self.data_dir / "initial_password.txt"
            pw_file.write_text(f"username: {DEFAULT_USERNAME}\npassword: {password}\n")
            pw_file.chmod(0o600)
            print(f"[onegpu] Created dashboard login '{DEFAULT_USERNAME}'. "
                  f"Initial password stored in {pw_file}", flush=True)
        return json.loads(self._creds_file.read_text())

    def verify(self, username: str, password: str) -> bool:
        c = self._load_credentials()
        return (hmac.compare_digest(username, c["username"])
                and hmac.compare_digest(self._hash(password, bytes.fromhex(c["salt"])), c["password_hash"]))

    @property
    def username(self) -> str:
        return self._load_credentials()["username"]

    def set_password(self, new_password: str) -> None:
        c = self._load_credentials()
        salt = os.urandom(16)
        c.update(salt=salt.hex(), password_hash=self._hash(new_password, salt))
        self._save(c)
        (self.data_dir / "initial_password.txt").unlink(missing_ok=True)
