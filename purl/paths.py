"""Output paths for standalone runs and for commands using the old checkout."""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
# Installed wheels should write to the working directory, never to site-packages.
PROJECT = PACKAGE.parent if (PACKAGE.parent / "pyproject.toml").is_file() else Path.cwd()


def _legacy_checkout() -> Path | None:
    """Keep legacy output defaults when launched from the linked research checkout."""
    if root := os.environ.get("PURL_LEGACY_ROOT"):
        return Path(root).expanduser().resolve()
    for root in (Path(__file__).absolute().parents[1], Path.cwd()):
        link = root / "purl"
        if link.is_symlink() and link.resolve() == PACKAGE and (root / "projects/safe_crl").is_dir():
            return root
    return None


LEGACY_ROOT = _legacy_checkout()
ARTIFACTS = Path(os.environ.get("PURL_ARTIFACTS", PROJECT / "artifacts")).expanduser().resolve()

if LEGACY_ROOT is not None and "PURL_ARTIFACTS" not in os.environ:
    _projects = LEGACY_ROOT / "projects"
    _pipelines = _projects / "safe_crl/pipelines/trajectory_retention"
    CONTROL = _projects / "safe_policy_optimisation/artifacts"
    FROZENLAKE = _pipelines / "frozenlake/artifacts"
    COLOSSEUM = _pipelines / "colosseum/artifacts"
    BELLMAN = _projects / "bellman_certificate/results"
else:
    CONTROL = ARTIFACTS / "control"
    FROZENLAKE = ARTIFACTS / "frozenlake"
    COLOSSEUM = ARTIFACTS / "colosseum"
    BELLMAN = ARTIFACTS / "bellman_certificate"
