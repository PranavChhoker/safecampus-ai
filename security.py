"""Security, RBAC, Fernet authenticated clip encryption, and audit-chain hashing (DPDP-ready)."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet, InvalidToken

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_KEY_PATH = BASE_DIR / "runtime" / "clip.key"

ROLE_PERMISSIONS: dict[str, set[str]] = {
    "teacher": {"view_live", "view_queue", "confirm", "dismiss"},
    "admin": {
        "view_live",
        "view_queue",
        "confirm",
        "dismiss",
        "download_clip",
        "export_report",
        "delete_clip",
        "configure",
        "retrain",
        "view_audit",
        "prune",
    },
}


def has_permission(role: str | None, perm: str) -> bool:
    if not role:
        return False
    return perm in ROLE_PERMISSIONS.get(role.lower(), set())


def hash_password(password: str, salt: bytes | None = None) -> str:
    """Hash a password with salted PBKDF2-HMAC-SHA256."""
    use_salt = salt if salt is not None else secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), use_salt, 120_000)
    return f"pbkdf2_sha256${use_salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Constant-time verification against a PBKDF2-HMAC-SHA256 encoded string."""
    parts = stored_hash.split("$")
    if len(parts) != 3 or parts[0] != "pbkdf2_sha256":
        return False
    salt = bytes.fromhex(parts[1])
    expected = parts[2]
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000).hex()
    return hmac.compare_digest(actual, expected)


def _configured_users() -> tuple[dict[str, dict[str, str]], bool]:
    """Load RBAC credentials from env vars (falling back to demo creds with warning flag)."""
    admin_pw = os.getenv("ADMIN_PASSWORD", "")
    teacher_pw = os.getenv("TEACHER_PASSWORD", "")
    using_demo_defaults = not (admin_pw and teacher_pw)

    users = {
        os.getenv("ADMIN_USERNAME", "admin").strip().lower(): {
            "role": "admin",
            "display": "Principal / Admin",
            "hash": os.getenv("ADMIN_PASSWORD_HASH") or hash_password(admin_pw or "admin123"),
        },
        os.getenv("TEACHER_USERNAME", "teacher").strip().lower(): {
            "role": "teacher",
            "display": "Classroom Teacher",
            "hash": os.getenv("TEACHER_PASSWORD_HASH") or hash_password(teacher_pw or "teacher123"),
        },
    }
    return users, using_demo_defaults


def authenticate_user(username: str, password: str) -> tuple[bool, str | None, str, bool]:
    """Return (ok, role, display_name, using_demo_defaults)."""
    users, using_demo = _configured_users()
    entry = users.get(username.strip().lower())
    if not entry:
        return False, None, "", using_demo
    if verify_password(password, entry["hash"]):
        return True, entry["role"], entry["display"], using_demo
    return False, None, "", using_demo


def get_or_create_fernet_key(key_path: Path | None = None) -> bytes:
    """Load Fernet key from CLIP_ENCRYPTION_KEY env var or local runtime key file."""
    env_key = os.getenv("CLIP_ENCRYPTION_KEY", "").strip()
    if env_key:
        return env_key.encode("utf-8")

    target = key_path or DEFAULT_KEY_PATH
    if target.exists():
        return target.read_bytes().strip()

    target.parent.mkdir(parents=True, exist_ok=True)
    key = Fernet.generate_key()
    target.write_bytes(key)
    return key


def encrypt_clip_file(mp4_path: Path, key_path: Path | None = None) -> Path:
    """Encrypt an MP4 clip in place to `.mp4.enc` using Fernet (AES-128-CBC + HMAC-SHA256)."""
    fernet = Fernet(get_or_create_fernet_key(key_path))
    raw = mp4_path.read_bytes()
    token = fernet.encrypt(raw)
    enc_path = mp4_path.with_suffix(mp4_path.suffix + ".enc")
    enc_path.write_bytes(token)
    mp4_path.unlink(missing_ok=True)
    return enc_path


def is_encrypted_clip(path_str: str | None) -> bool:
    return bool(path_str) and str(path_str).lower().endswith(".enc")


def read_clip_bytes(path_str: str, key_path: Path | None = None) -> bytes:
    """Return plaintext MP4 bytes whether the clip is stored encrypted or unencrypted."""
    p = Path(path_str)
    data = p.read_bytes()
    if not is_encrypted_clip(path_str):
        return data
    fernet = Fernet(get_or_create_fernet_key(key_path))
    try:
        return fernet.decrypt(data)
    except InvalidToken as exc:
        raise ValueError("Clip decryption failed — invalid or changed CLIP_ENCRYPTION_KEY.") from exc


def compute_audit_entry_hash(prev_hash: str, record: dict[str, Any]) -> str:
    """Compute SHA-256 link hash for tamper-evident audit log chaining."""
    canonical = json.dumps(record, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(f"{prev_hash}|{canonical}".encode("utf-8")).hexdigest()
