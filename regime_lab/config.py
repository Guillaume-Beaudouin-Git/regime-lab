"""Paths and environment configuration."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
MANIFESTS = DATA / "manifests"
CACHE = DATA / "cache"

for _d in (RAW, MANIFESTS, CACHE):
    _d.mkdir(parents=True, exist_ok=True)

FRED_API_KEY: str | None = os.getenv("FRED_API_KEY") or None

#: Locations inside the private sibling repository that three scripts read. They are
#: configuration: each is given by an environment variable (.env, which is gitignored), and
#: no folder name and no module name of that repository is written in this one. Each entry
#: says whether the variable must name a file or a folder, and what it is.
PRIVATE_LOCATIONS = {
    "REGIME_LAB_PRIVATE_DAILY":
        ("folder", "the folder of back-adjusted daily futures, one parquet file per contract"),
    "REGIME_LAB_PRIVATE_SIMULATOR":
        ("file", "the Python file of the audited propfirm barrier simulator"),
    "REGIME_LAB_PRIVATE_PROPFIRM_RULES":
        ("file", "the Python file that holds the canonical propfirm rule constants"),
}


def private_location(variable: str) -> Path | None:
    """The private location `variable` names, or None.

    None when the variable is unset, when the location does not exist, or when it is a
    folder where a file is expected (or the reverse)."""
    kind, _ = PRIVATE_LOCATIONS[variable]
    configured = os.environ.get(variable, "").strip()
    if not configured:
        return None
    path = Path(configured).expanduser()
    right_kind = path.is_file() if kind == "file" else path.is_dir()
    return path if right_kind else None


def legacy_hint() -> str:
    """One sentence for a machine whose .env still carries the variable read until 2026-11-28."""
    if not os.environ.get("SIMULATOR_PATH"):
        return ""
    return ("SIMULATOR_PATH is set: it is no longer read. It was replaced on 2026-11-28 by one "
            "variable per location.")


def require_private_location(variable: str, script: str) -> Path:
    """The private location `variable` names, or an exit that says what to set and where.

    The message never prints the configured value: an error pasted into a document must
    not carry a path of the private repository with it."""
    path = private_location(variable)
    if path is not None:
        return path
    kind, what = PRIVATE_LOCATIONS[variable]
    configured = os.environ.get(variable, "").strip()
    if not configured:
        state = "is not set"
    elif not Path(configured).expanduser().exists():
        state = "is set, but to a location that does not exist"
    else:
        state = f"is set, but not to a {kind}"
    hint = legacy_hint()
    raise SystemExit(
        f"{script} needs {what}, which lives in a private sibling repository and is not "
        f"part of this one.\n{variable} {state}. Set it in .env; .env.example says what it "
        f"must point at." + (f"\n{hint}" if hint else "")
    )


#: First date the research sample may reference.
SAMPLE_START = "1990-01-01"
