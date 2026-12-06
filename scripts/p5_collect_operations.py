"""Publish P2's read-only metrics to an atomic dashboard snapshot."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import time

from stock_pipeline.streaming.ops.monitor import snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            payload = {"status": "observed", "metrics": snapshot()}
        except Exception:
            payload = {"status": "unavailable", "metrics": {"alerts": ["stream_monitor_unavailable"]}}
        payload["checked_at"] = datetime.now(timezone.utc).isoformat()
        with tempfile.NamedTemporaryFile("w", dir=args.directory, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, sort_keys=True)
        os.replace(temporary, args.directory/"stream-status.json")
        print(json.dumps({"status": payload["status"], "checked_at": payload["checked_at"]}), flush=True)
        if args.once:
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
