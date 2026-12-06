#!/usr/bin/env bash
set -euo pipefail

dashboard_url="${DASHBOARD_URL:-http://localhost:5173}"

curl --fail --silent --show-error "${dashboard_url}/" >/dev/null
curl --fail --silent --show-error "${dashboard_url}/api/health" >/dev/null
curl --fail --silent --show-error "${dashboard_url}/api/health/live" >/dev/null
curl --fail --silent --show-error "${dashboard_url}/api/health/ready" | python3 -c '
import json
import sys
from datetime import datetime

report = json.load(sys.stdin)
assert report["status"] == "ok", report
assert report["checks"] == {"postgres": "ok", "redis": "ok"}, report
assert datetime.fromisoformat(report["checked_at"]).utcoffset() is not None
'

echo "Dashboard and API smoke checks passed at ${dashboard_url}."
