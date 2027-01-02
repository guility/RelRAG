"""Render local S3 policy into a private volume, never into the source tree."""

import json
import os

admin = {
    "name": "bootstrap",
    "credentials": [{"accessKey": "local-bootstrap", "secretKey": os.environ["BOOTSTRAP_SECRET"]}],
    "actions": ["Admin", "Read", "List"],
}
client = {
    "name": "relrag",
    "credentials": [{"accessKey": "local-relrag", "secretKey": os.environ["CLIENT_SECRET"]}],
    "actions": [
        f"{action}:{bucket}"
        for bucket in ("relrag-ingress", "relrag-blobs")
        for action in ("Read", "Write", "List")
    ],
}
os.umask(0o077)
with open("/policy/s3.json.tmp", "w", encoding="utf-8") as output:
    json.dump({"identities": [admin, client]}, output)
    os.fchown(output.fileno(), 1000, 1000)
    os.fchmod(output.fileno(), 0o600)
os.replace("/policy/s3.json.tmp", "/policy/s3.json")
