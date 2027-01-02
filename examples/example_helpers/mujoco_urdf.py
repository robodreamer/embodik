"""Helpers for loading URDFs into MuJoCo without ``package://`` mesh URIs."""

from __future__ import annotations

import hashlib
import re
import tempfile
from pathlib import Path

_PACKAGE_URI = re.compile(r'filename="package://([^"]+)"')


def materialize_mujoco_urdf(urdf_path: str | Path, *, cache_name: str = "embodik_mujoco") -> Path:
    """Rewrite ``package://`` mesh references to absolute paths for MuJoCo.

    MuJoCo does not resolve ROS-style ``package://`` URIs. When the source URDF
    uses them (for example ``robot_descriptions`` Panda assets under
    ``package://example-robot-data/...``), write a temporary URDF next to a
    content hash so repeated loads reuse the same file.
    """
    src = Path(urdf_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"URDF not found: {src}")

    text = src.read_text(encoding="utf-8")
    if "package://" not in text:
        return src

    # robot_descriptions Panda URDFs live under
    # .../example-robot-data/robots/panda_description/urdf/panda.urdf
    # and reference package://example-robot-data/robots/...
    package_root = src.parents[3] if len(src.parents) >= 4 else src.parent

    def _repl(match: re.Match[str]) -> str:
        rel = match.group(1)
        # Prefer resolving under the package root that owns the description.
        candidate = package_root / rel
        if not candidate.exists():
            # Fall back: strip a leading package name and search from parents.
            parts = Path(rel).parts
            if len(parts) >= 2:
                stripped = Path(*parts[1:])
                for parent in src.parents:
                    alt = parent / stripped
                    if alt.exists():
                        candidate = alt
                        break
                    alt = parent / rel
                    if alt.exists():
                        candidate = alt
                        break
        return f'filename="{candidate}"'

    rewritten = _PACKAGE_URI.sub(_repl, text)
    digest = hashlib.md5(rewritten.encode("utf-8")).hexdigest()[:12]
    cache_dir = Path(tempfile.gettempdir()) / cache_name
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"{src.stem}_{digest}.urdf"
    if not out.exists():
        out.write_text(rewritten, encoding="utf-8")
    return out
