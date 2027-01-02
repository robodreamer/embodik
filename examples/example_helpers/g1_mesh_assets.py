"""Ensure Unitree G1 visual meshes are real geometry, not Git LFS pointers.

Release wheels are built with ``actions/checkout`` ``lfs: true`` and, after the
uppercase ``*.STL`` packaging fix, ship the ~47 MB mesh set. Source checkouts
or broken installs may still see 130-byte LFS pointer files. In that case this
helper downloads the meshes into a user cache and verifies SHA-256 against
``examples/assets/g1/visual/meshes.sha256.json``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

LOGGER = logging.getLogger(__name__)

_MESH_DIR = Path(__file__).resolve().parents[1] / "assets/g1/visual/meshes"
_MANIFEST = Path(__file__).resolve().parents[1] / "assets/g1/visual/meshes.sha256.json"
_DEFAULT_REF = "main"
_MEDIA_TMPL = (
    "https://media.githubusercontent.com/media/robodreamer/embodik/"
    "{ref}/examples/assets/g1/visual/meshes/{name}"
)


def _is_lfs_pointer(path: Path) -> bool:
    if not path.is_file():
        return True
    if path.stat().st_size > 1024:
        return False
    try:
        head = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    return head.startswith("version https://git-lfs.github.com/spec/v1")


def _load_manifest() -> dict[str, dict[str, object]]:
    data = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    files = data.get("files", {})
    if not isinstance(files, dict) or not files:
        raise RuntimeError(f"G1 mesh manifest missing or empty: {_MANIFEST}")
    return files


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cache_root() -> Path:
    override = os.environ.get("EMBODIK_G1_MESH_CACHE")
    if override:
        return Path(override).expanduser().resolve()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return (base / "embodik" / "g1_visual_meshes").resolve()


def g1_visual_meshes_ready(mesh_dir: Path | None = None) -> bool:
    """Return True when every manifest mesh exists and is not an LFS pointer."""
    mesh_dir = _MESH_DIR if mesh_dir is None else Path(mesh_dir)
    if not _MANIFEST.is_file():
        return mesh_dir.is_dir() and any(mesh_dir.glob("*.STL"))
    for name in _load_manifest():
        path = mesh_dir / name
        if _is_lfs_pointer(path):
            return False
    return True


def ensure_g1_visual_meshes(*, mesh_dir: Path | None = None, ref: str | None = None) -> Path:
    """Return a directory of verified G1 visual meshes.

    Prefers the bundled ``examples/assets/g1/visual/meshes`` directory when it
    already holds real geometry. Otherwise downloads into the user cache with
    SHA-256 checks and a clear error if verification fails.
    """
    bundled = _MESH_DIR if mesh_dir is None else Path(mesh_dir)
    if g1_visual_meshes_ready(bundled):
        return bundled

    if not _MANIFEST.is_file():
        raise RuntimeError(
            "G1 visual meshes look like Git LFS pointers (or are missing), and "
            f"no checksum manifest was found at {_MANIFEST}. "
            "From a repository checkout run `git lfs pull "
            "--include='examples/assets/g1/visual/meshes/**'`, or install a "
            "wheel built with LFS-enabled packaging."
        )

    manifest = _load_manifest()
    cache = _cache_root()
    cache.mkdir(parents=True, exist_ok=True)
    ref = ref or os.environ.get("EMBODIK_G1_MESH_REF", _DEFAULT_REF)
    missing: list[str] = []

    for name, meta in manifest.items():
        expected = str(meta["sha256"])
        dest = cache / name
        if dest.is_file() and not _is_lfs_pointer(dest) and _sha256(dest) == expected:
            continue
        url = _MEDIA_TMPL.format(ref=ref, name=name)
        LOGGER.info("Downloading G1 visual mesh %s", name)
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                payload = response.read()
        except urllib.error.URLError as exc:
            missing.append(f"{name} ({exc})")
            continue
        digest = hashlib.sha256(payload).hexdigest()
        if digest != expected:
            missing.append(f"{name} (sha256 mismatch: got {digest}, expected {expected})")
            continue
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_bytes(payload)
        tmp.replace(dest)

    if missing:
        preview = "; ".join(missing[:3])
        raise RuntimeError(
            "Failed to fetch G1 visual meshes with checksum verification. "
            f"First failures: {preview}. "
            "From a repository checkout run `git lfs pull "
            "--include='examples/assets/g1/visual/meshes/**'`. "
            "Release wheels package the meshes directly "
            "(~47 MB raw; Linux wheels grow ~20 MB compressed vs 0.26.0)."
        )

    for name, meta in manifest.items():
        dest = cache / name
        if _is_lfs_pointer(dest) or _sha256(dest) != str(meta["sha256"]):
            raise RuntimeError(f"G1 mesh cache failed verification for {name}")
    return cache


def rewrite_g1_urdf_meshdir(urdf_path: Path, mesh_dir: Path) -> Path:
    """Rewrite relative ``meshes/...`` references to absolute paths under mesh_dir."""
    src = Path(urdf_path)
    text = src.read_text(encoding="utf-8")
    mesh_dir = Path(mesh_dir).resolve()
    rewritten = text.replace('filename="meshes/', f'filename="{mesh_dir.as_posix()}/')
    if rewritten == text:
        return src
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        suffix=f"_{src.stem}_meshes.urdf",
        prefix="embodik_g1_",
        delete=False,
        encoding="utf-8",
    )
    with handle:
        handle.write(rewritten)
    return Path(handle.name)
