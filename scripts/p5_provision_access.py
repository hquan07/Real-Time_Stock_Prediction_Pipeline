"""Create a private dashboard identity directory without printing the token."""

import argparse
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import secrets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--user-id", required=True)
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--scopes", nargs="+", default=["portfolio:read", "research:read", "alerts:read", "alerts:write", "ops:read"])
    args = parser.parse_args()
    allowed = {"portfolio:read", "research:read", "alerts:read", "alerts:write", "ops:read"}
    if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,50}", args.user_id) or not 1 <= args.days <= 90 or not set(args.scopes).issubset(allowed):
        parser.error("Invalid user, scope or lifetime")
    args.directory.mkdir(parents=True, mode=0o700, exist_ok=False)
    (args.directory/"identities").mkdir(mode=0o700)
    token = secrets.token_urlsafe(48)
    identity = {sha256(token.encode()).hexdigest(): {
        "user_id": args.user_id, "scopes": args.scopes,
        "expires_at": (datetime.now(timezone.utc)+timedelta(days=args.days)).isoformat(),
    }}
    for name, content in (("identities/principals.json", json.dumps(identity, indent=2)), ("access-token.txt", token+"\n")):
        descriptor = os.open(args.directory/name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w") as stream:
            stream.write(content)
    print("Identity created. Read access-token.txt locally; mount only the identities directory into the API.")


if __name__ == "__main__":
    main()
