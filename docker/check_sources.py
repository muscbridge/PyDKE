"""Check that installed FSL packages retain the expected sources and license."""

import json
import os
from pathlib import Path


def check_sources(prefix):
    if not (prefix / "LICENCE.FSL").read_text().strip():
        raise RuntimeError("FSL license is empty")
    sources = set()
    for metadata in (prefix / "conda-meta").glob("*.json"):
        package = json.loads(metadata.read_text())
        sources.update(path for path in package.get("files", []) if path.startswith("src/"))
    required = {"src/fsl-eddy/eddy.cpp", "src/fsl-topup/topup.cpp", "src/fsl-bet2/bet2.cpp"}
    if required - sources:
        raise RuntimeError(f"Missing source metadata for {sorted(required - sources)}")
    missing = sorted(path for path in sources if not (prefix / path).exists())
    if missing:
        raise RuntimeError(f"{len(missing)} missing FSL source paths, including {missing[:5]}")
    print(f"PASS  FSL license and {len(sources)} source paths listed by the installed packages")


if __name__ == "__main__":
    check_sources(Path(os.environ["FSLDIR"]))
