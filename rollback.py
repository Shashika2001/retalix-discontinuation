"""
rollback.py - Switch the deployed model version (models/latest.json) in one command.

    python rollback.py --list                        show versions, mark the deployed one
    python rollback.py                               go back to the previous full (non-quick) version
    python rollback.py --to v1.0.0_20261126_172944   deploy a specific version

Every version trained by src.train stays in models/ (model .joblib files,
metadata_<version>.json, reference sample). This script only rewrites the
pointer file and appends to models/deploy_history.json. Restart the service
afterwards (docker compose restart api) so it loads the new version.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone

from src import config

LATEST = config.MODELS_DIR / "latest.json"
HISTORY = config.MODELS_DIR / "deploy_history.json"


def versions() -> list[dict]:
    out = []
    for p in sorted(config.MODELS_DIR.glob("metadata_*.json")):
        m = json.loads(p.read_text())
        missing = [f for f in m["model_paths"].values() if not (config.PROJECT_ROOT / f).exists()]
        out.append({"version": m["version"], "file": p.name, "quick": m.get("quick", False),
                    "run_id": m["run_id"], "complete": not missing,
                    "test_f1": round(m["test_edition_93"][m["chosen_model"]]["f1"], 4)})
    return sorted(out, key=lambda v: v["run_id"])


def deployed() -> str:
    return json.loads(LATEST.read_text())["metadata"]


def switch(target: dict, reason: str) -> None:
    before = deployed()
    LATEST.write_text(json.dumps({"metadata": target["file"]}, indent=2) + "\n")
    hist = json.loads(HISTORY.read_text()) if HISTORY.exists() else []
    hist.append({"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "from": before, "to": target["file"], "reason": reason})
    HISTORY.write_text(json.dumps(hist, indent=2) + "\n")
    print(f"Deployed {target['version']} (was {before}). Restart the service: docker compose restart api")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--to", help="version to deploy, e.g. v1.0.0_20261126_172944")
    ap.add_argument("--reason", default="manual rollback")
    a = ap.parse_args()
    vs, cur = versions(), deployed()

    if a.list:
        for v in vs:
            mark = "*" if v["file"] == cur else " "
            flags = ("quick " if v["quick"] else "") + ("" if v["complete"] else "MISSING-FILES")
            print(f"{mark} {v['version']:<34} test F1 {v['test_f1']}  {flags}")
        return 0

    if a.to:
        target = next((v for v in vs if v["version"] == a.to), None)
        if target is None:
            print(f"unknown version {a.to}; see python rollback.py --list")
            return 1
    else:
        full = [v for v in vs if not v["quick"] and v["complete"]]
        idx = next((i for i, v in enumerate(full) if v["file"] == cur), len(full))
        if idx == 0:
            print("no earlier full version to roll back to")
            return 1
        target = full[idx - 1]
    if not target["complete"]:
        print(f"{target['version']} is missing model files; refusing to deploy it")
        return 1
    if target["file"] == cur:
        print(f"{target['version']} is already deployed")
        return 0
    switch(target, a.reason)
    return 0


if __name__ == "__main__":
    sys.exit(main())
