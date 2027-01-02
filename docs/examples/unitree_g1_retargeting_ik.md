# Unitree G1 Retargeting IK Example

`examples/07_unitree_g1_retargeting_ik.py` is a Viser-based whole-body IK demo
for Unitree G1. It exposes palm, foot, and pelvis target frames, synthetic
retargeting playback, CoM support-polygon visualization, and optional
self-collision constraints.

<video autoplay muted loop playsinline controls width="100%" src="../../assets/media/unitree_g1_retargeting_ik.mp4"></video>

## What It Covers

- Five interactive transform controls: right palm, left palm, right foot, left
  foot, and pelvis.
- Per-target enable checkboxes so a subset of target frames can drive IK.
- Synthetic retargeting clips that reuse the same IK path as interactive gizmo
  control.
- Optional CoM support-polygon constraint with combined CoM marker, drop line,
  and support polygon visualization.
- Optional self-collision constraints with debug closest-pair visualization.
- Reduced IK model by default so hand/finger joints do not dominate solve cost.

## Run It

Install and copy the example bundle once using the
[Installation Guide](../installation.md#examples). Then run:

```bash
cd embodik_examples
python 07_unitree_g1_retargeting_ik.py
```

From a repository checkout, use Pixi:

```bash
pixi run python examples/07_unitree_g1_retargeting_ik.py
```

## Assets

The example ships a minimal Unitree G1 visual asset subset under
`examples/assets/g1/visual/`. It contains the BSD-3-Clause upstream license,
the visual URDF, and the 93 mesh files directly referenced by that URDF
(`meshes/*.STL`, about 47 MB of real geometry stored in Git LFS). Those
uppercase `.STL` meshes are included in the `embodik-examples` bundle and in
release wheels built with LFS checkout. The 0.26.0 Linux wheels omitted them
because packaging only matched lowercase `*.stl`; the 0.26.0 macOS wheels and
sdist already contained the real meshes. Adding them to Linux wheels grows
each manylinux artifact by about 20 MB compressed (46.61 MB raw), to roughly
50 MB versus 29.98–30.00 MB on 0.26.0. macOS wheels stay near 46 MB.

If a checkout still has Git LFS pointer files instead of geometry, the example
downloads the meshes into a user cache and verifies SHA-256 against
`examples/assets/g1/visual/meshes.sha256.json`, with a clear error when
verification fails. From a repository clone you can also run
`git lfs pull --include='examples/assets/g1/visual/meshes/**'`.

The reduced box-collision URDF used for collision-aware IK is bundled under
`examples/assets/g1/generated/` and is used by default. Override the visual
model with `EMBODIK_G1_URDF`, or override the collision model with
`EMBODIK_G1_COLLISION_URDF`, when testing custom models.

## Headless Checks

The public example keeps smoke-test flags for regression coverage. The
`examples/harnesses/` package (including `g1_headless_harnesses.py`) ships in
the example bundle so these flags work after `embodik-examples --copy`:

```bash
python 07_unitree_g1_retargeting_ik.py --headless-smoke-steps 4
python 07_unitree_g1_retargeting_ik.py --headless-com-smoke
python 07_unitree_g1_retargeting_ik.py --headless-ik-smoke-steps 20 --headless-reset-interval 8
```

The performance harness lives separately:

```bash
python harnesses/g1_four_gizmo_ik_benchmark.py --max-steps 2 --reset-interval 8 --quiet
```
