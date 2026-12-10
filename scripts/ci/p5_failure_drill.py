"""Exercise P5 failure/recovery using only a named disposable Compose stack."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", choices=["p5-ci-test", "stock-p5-release-drill"], required=True)
    parser.add_argument("--compose-file", required=True)
    args = parser.parse_args()
    directory = Path(os.environ["P5_TEST_DIR"])
    if not str(directory.resolve()).startswith("/tmp/"):
        parser.error("Test files must be under /tmp")
    tokens = json.loads((directory/"access/tokens.json").read_text())
    base = os.environ["P5_TEST_URL"]+"/api/v1"
    compose = ["docker", "compose", "-p", args.project, "-f", args.compose_file]

    def docker(*arguments):
        subprocess.run(compose+list(arguments), check=True, capture_output=True)

    def call(path, expected=200):
        try:
            response = urlopen(Request(base+path, headers={"Authorization": "Bearer "+tokens["alice"]}), timeout=10)
        except HTTPError as error:
            response = error
        assert response.status == expected, (path, response.status, expected)
        return json.loads(response.read())

    def recovered(path):
        for _ in range(30):
            try:
                return call(path)
            except (AssertionError, URLError):
                time.sleep(1)
        raise AssertionError("Recovery timeout: "+path)

    identities = directory/"access/principals.json"
    original = identities.read_text()
    backup = directory/"backup/backup-status.json"
    report = backup.read_text()
    stream = directory/"backup/stream-status.json"
    previous_stream = stream.read_text() if stream.exists() else None
    minute = str(int(time.time())//60)
    try:
        mapping = json.loads(original)
        mapping.pop(sha256(tokens["alice"].encode()).hexdigest())
        identities.write_text(json.dumps(mapping))
        call('/session', 401)
        identities.write_text(original)
        call('/session')
        docker('exec','-T','redis','redis-cli','SET','p5:requests:alice','120','EX','60')
        call('/session',429)
        docker('exec','-T','redis','redis-cli','DEL','p5:requests:alice')
        docker('stop','redis')
        assert call('/health/ready')['status']=='degraded'
        call('/session',503)
        docker('start','redis')
        recovered('/session')
        docker('stop','postgres')
        call('/health/ready',503)
        call('/stock/P5EMPTY?period=1W',503)
        assert call('/health/live')['status']=='ok'
        docker('start','postgres')
        recovered('/health/ready')
        stream.write_text(json.dumps({'checked_at':datetime.now(timezone.utc).isoformat(),
            'status':'observed','metrics':{'alerts':['consumer_lag'],'lag_records':1001}}))
        backup.write_text(json.dumps({'completed_at':datetime.now(timezone.utc).isoformat(),'restore_verified':False}))
        codes = {row['code'] for row in recovered('/operations')['alerts']}
        assert {'consumer_lag','database_backup_unverified'}.issubset(codes)
        backup.write_text(report)
        stream.write_text(json.dumps({'checked_at':datetime.now(timezone.utc).isoformat(),
            'status':'observed','metrics':{'alerts':[],'lag_records':0}}))
        codes = {row['code'] for row in call('/operations')['alerts']}
        assert 'consumer_lag' not in codes and 'database_backup_unverified' not in codes
        stream.write_text(json.dumps({'checked_at':'2020-01-01T00:00:00+00:00'}))
        assert 'stream_telemetry_stale_or_missing' in {row['code'] for row in call('/operations')['alerts']}
        docker('exec','-T','redis','redis-cli','HSET','p5:http:minute:'+minute,'requests','101','errors','10')
        assert 'api_error_ratio_high' in {row['code'] for row in call('/operations')['alerts']}
        print(json.dumps({'revocation':'passed','rate_limit':'passed','dependency_recovery':'passed',
                          'lag_backup_stale_api_alerts':'passed'}))
    finally:
        identities.write_text(original)
        backup.write_text(report)
        if previous_stream is None:
            stream.unlink(missing_ok=True)
        else:
            stream.write_text(previous_stream)
        docker('start','postgres','redis')
        docker('exec','-T','redis','redis-cli','DEL','p5:requests:alice','p5:http:minute:'+minute)


if __name__ == '__main__':
    main()
