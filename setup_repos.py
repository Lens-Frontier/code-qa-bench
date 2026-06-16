#!/usr/bin/env python3
"""Clone benchmark repos into the repos/ directory."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import re

REPOS_JSON = Path(__file__).parent / "repos.json"
REPOS_DIR = Path(__file__).parent / "repos"

_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")


def _is_commit_sha(ref: str) -> bool:
    return bool(_SHA_RE.match(ref))


def setup_repos() -> None:
    repos = json.loads(REPOS_JSON.read_text())
    REPOS_DIR.mkdir(exist_ok=True)

    enabled = {k: v for k, v in repos.items() if v.get("enabled", True)}
    skipped = len(repos) - len(enabled)
    if skipped:
        print(f"  ({skipped} repos disabled in repos.json)")

    for name, info in enabled.items():
        dest = REPOS_DIR / name
        if dest.exists():
            print(f"  [skip] {name} — already cloned")
            continue

        url = info["url"]
        ref = info.get("ref", "main")
        print(f"  [clone] {name} from {url} (ref={ref})")

        if _is_commit_sha(ref):
            # Can't shallow-clone by commit SHA with --branch.
            # Instead: init, fetch the single commit, checkout.
            dest.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "init"], cwd=str(dest), check=True)
            subprocess.run(
                ["git", "remote", "add", "origin", url],
                cwd=str(dest),
                check=True,
            )
            subprocess.run(
                ["git", "fetch", "--depth", "1", "origin", ref],
                cwd=str(dest),
                check=True,
            )
            subprocess.run(
                ["git", "checkout", "FETCH_HEAD"],
                cwd=str(dest),
                check=True,
            )
        else:
            # Branch or tag — standard shallow clone
            subprocess.run(
                ["git", "clone", "--depth", "1", "--branch", ref, url, str(dest)],
                check=True,
            )

    print(f"\nDone — {len(enabled)} repos ready in {REPOS_DIR}")


if __name__ == "__main__":
    setup_repos()
