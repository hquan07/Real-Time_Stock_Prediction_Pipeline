"""Generate disposable integration identities without exposing access tokens."""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets


def main():
    directory = Path(os.environ["P5_TEST_DIR"])
    if not str(directory.resolve()).startswith("/tmp/"):
        raise RuntimeError("Disposable P5 identities must be under /tmp")
    (directory/"access").mkdir(parents=True, exist_ok=True)
    (directory/"backup").mkdir(exist_ok=True)
    for name in ("backup-status.json", "stream-status.json"):
        (directory/"backup"/name).unlink(missing_ok=True)
    tokens = {name: secrets.token_urlsafe(48) for name in ("alice", "bob", "reader", "expired")}
    records = {sha256(token.encode()).hexdigest(): {
        "user_id": name,
        "scopes": ["alerts:read"] if name == "reader" else ["portfolio:read", "research:read", "alerts:read", "alerts:write", "ops:read"],
        "expires_at": (datetime.now(timezone.utc)+timedelta(days=-1 if name == "expired" else 1)).isoformat(),
    } for name, token in tokens.items()}
    for name, payload in (("principals.json", records), ("tokens.json", tokens)):
        path = directory/"access"/name
        path.write_text(json.dumps(payload))
        path.chmod(0o600)


if __name__ == "__main__":
    main()
