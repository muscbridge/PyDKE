"""Apply just the CLI and distribution-name fixes to the verified release install."""

import base64
import csv
import hashlib
import sys
from pathlib import Path


def apply_cli(source: Path, site: Path):
    record = site / "pydke-2.0.0.dist-info/RECORD"
    with record.open(newline="") as stream:
        rows = list(csv.reader(stream))
    for name in ("pydesigner/main.py", "pydesigner/__init__.py"):
        payload = (source / name).read_bytes()
        digest = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).decode().rstrip("=")
        entry, = (row for row in rows if row[0] == name)
        entry[1:] = ["sha256=" + digest, str(len(payload))]
        (site / name).write_bytes(payload)
    with record.open("w", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerows(rows)


if __name__ == "__main__":
    apply_cli(Path(sys.argv[1]), Path(sys.argv[2]))
