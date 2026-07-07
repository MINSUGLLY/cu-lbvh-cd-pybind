# cucollide

**GPU BVH broadphase + IPC barrier collision forces for PyTorch.**

`cucollide` is a self-contained CUDA extension for collision handling in
cloth / deformable-body simulation. It builds a linear BVH (LBVH) over triangle
meshes entirely on the GPU, runs broadphase queries against it, and evaluates
[IPC](https://ipc-sim.github.io/)-style log-barrier penalty forces with exact
point–triangle and edge–edge distance gradients — all through PyTorch tensors,
with zero CPU↔GPU copies in the hot path.

[中文文档 (Chinese README)](README_zh.md)

## Features

- **Fast LBVH** ([Karras 2012](https://research.nvidia.com/publication/2012-06_maximizing-parallelism-construction-bvhs-octrees-and-k-d-trees)) —
  Morton-code radix sort + parallel topology build + bottom-up AABB refit.
  Rebuilt from scratch every frame, so fully dynamic meshes are free.
- **Broadphase** — per-vertex vs. face-AABB and per-edge vs. edge-AABB queries
  with a `d_hat` activation margin, compacted into `(i, j)` candidate pairs.
- **IPC barrier forces** — analytic `d²` gradients for all 7 point–triangle and
  9 edge–edge closest-feature configurations (ported from the
  [IPC Toolkit](https://github.com/ipc-sim/ipc-toolkit) formulation):
  - one-sided (cloth vs. kinematic collider): `MeshCollider`
  - two-sided with Newton's-third-law scatter (cloth vs. itself): `SelfCollision`
- **OGC trust region** — per-primitive minimum-distance queries (`query_dmin`)
  and displacement-bound / penetration-recovery helpers implementing
  "Offset Geometric Contact" (Chen et al., SIGGRAPH 2025).
- **PyTorch-native** — tensors in, tensors out; composable with autograd-driven
  pipelines (forces are computed, not differentiated through).

## Installation

Requirements:

- Linux, NVIDIA GPU
- PyTorch ≥ 1.13 with CUDA support (install first, from [pytorch.org](https://pytorch.org))
- CUDA toolkit (`nvcc`) **matching your PyTorch CUDA version** — needed to
  compile the extension
- `ninja` (`pip install ninja`) — recommended for fast builds
- `trimesh` (optional) — only for `make_sphere_collider` / `make_collider_from_obj`

```bash
git clone https://github.com/USER/cucollide
cd cucollide
pip install . --no-build-isolation
```

`--no-build-isolation` makes the build compile against *your* installed torch
instead of pulling a possibly-mismatched wheel. To target specific GPU
architectures (e.g. for a docker image), set
`TORCH_CUDA_ARCH_LIST="8.0;8.6;9.0+PTX"` before installing.

**No-install / vendored use:** you can also just copy the `cucollide/` package
directory into your project. On first import it JIT-compiles the CUDA sources
(1–3 min, cached in `~/.cache/torch_extensions` afterwards).

Verify:

```bash
python -c "import cucollide; print(cucollide.__version__)"
python tests/test_corners.py       # ~70 numerical & corner-case tests
```

## Quick start

```python
import torch
from cucollide import MeshCollider, enumerate_unique_edges

# A collider is a triangle mesh: verts [V, 3] float, faces [F, 3] int.
collider = MeshCollider(verts, faces, kappa=1.0, d_hat=0.005)

cloth_edges = enumerate_unique_edges(cloth_faces)      # [E, 2] from [F, 3]

for frame in range(n_frames):
    collider.set_pose(transform=T_4x4)                  # rigid update (or verts=...)

    # IPC penalty force on every cloth vertex, [N, 3]:
    force = collider.compute_force(cloth_pos)                             # PT only
    force = collider.compute_force(cloth_pos, garment_edges=cloth_edges)  # PT + EE
```

Cloth-vs-cloth:

```python
from cucollide import SelfCollision

sc = SelfCollision(cloth_faces, kappa=1.0, d_hat=0.005)  # topology fixed here
force = sc.compute_force(cloth_pos)                       # [N, 3], sums to ~0
```

Low-level (bring your own filtering / kernels):

```python
from cucollide import BVH, compute_ipc_force

bvh = BVH(max_primitives=faces.shape[0])
bvh.build(verts, faces)                                   # per frame
pairs = bvh.query_candidate_pairs(query_pos, d_hat=0.005) # [M, 2] (vert, face)
force = compute_ipc_force(query_pos, verts, faces, pairs, kappa=1.0, d_hat=0.005)
```

Runnable versions: [examples/](examples/).

## Mesh format

| Input | Shape / dtype | Notes |
|---|---|---|
| vertices | `[V, 3]` `float32` CUDA tensor | other dtypes/devices auto-converted by the Python layer |
| faces | `[F, 3]` `int32` CUDA tensor | triangles only; `int64` (torch default) auto-converted; **F ≥ 2** |
| edges | `[E, 2]` int tensor | derived internally via `enumerate_unique_edges`; pass your own for the cloth side |

Winding: consistent CCW (outward normals) is required only by
`query_signed_distance` / penetration recovery; forces and distances are
winding-independent. Non-manifold meshes and triangle soups are fine.
`d_hat`, `r_search` and all distances are in world units.

Full specification and rationale: [docs/mesh_format.md](docs/mesh_format.md).

## The IPC barrier

Active when the squared distance `d² < d_hat²`:

```
B(d²)  = -κ (d² − d_hat²)² · log(d² / d_hat²)
B'(d²) = -κ [ 2 (d² − d_hat²) log(d²/d_hat²) + (d² − d_hat²)² / d² ]
```

Per-vertex force `F = −B'(d²) · ∂d²/∂x`, which grows unboundedly as `d² → 0`
(never lets primitives touch) and reaches exactly zero at `d = d_hat`
(C² continuous cutoff). `κ` (`kappa`) is the stiffness; the returned force is
in world units — divide by mass to get acceleration.

This is a **penalty** formulation: it does not do line-search / CCD like full
IPC solvers, so fast-moving objects can tunnel within one step. Pair it with
small steps, or with the included OGC trust-region truncation
(`query_dmin` + `compute_ogc_bound` + `truncate_displacement`) for a
non-penetration guarantee, and `query_signed_distance` +
`project_out_of_collider` for recovery when a kinematic collider overruns the
cloth. See [docs/algorithms.md](docs/algorithms.md).

## API overview

| Symbol | Purpose |
|---|---|
| `MeshCollider(verts, faces, kappa, d_hat)` | one-sided collider; `.set_pose()`, `.translate()`, `.compute_force()`, `.query_dmin()`, `.query_signed_distance()`, `.export_obj()` |
| `SelfCollision(faces, kappa, d_hat)` | two-sided cloth self-collision; `.compute_force()` |
| `BVH(max_primitives)` | raw LBVH; `.build()`, `.query_candidate_pairs()`, `.query_edge_edge_pairs()`, `.scene_aabb()` |
| `make_sphere_collider`, `make_collider_from_obj` | factories (need `trimesh`) |
| `enumerate_unique_edges(faces)` | `[F,3]` → deduplicated `[E,2]` |
| `compute_ipc_force`, `compute_ipc_ee_force` | low-level one-sided force kernels |
| `compute_ipc_pt_force_self`, `compute_ipc_ee_force_self` | two-sided (4-endpoint scatter) force kernels |
| `compute_pt_dmin`, `compute_ee_dmin`, `compute_pt_dmin_face_side`, `*_self` | per-primitive min distances (OGC) |
| `compute_pt_signed_distance` | closest-face signed distance + normal (recovery) |
| `compute_ogc_bound`, `truncate_displacement`, `project_out_of_collider`, … | OGC Python helpers |

Full reference with shapes and semantics: [docs/api.md](docs/api.md).

## Performance notes

- The BVH is **fully rebuilt** per `build()` — an O(n) GPU pipeline that is
  cheap enough (sub-millisecond for 10⁴–10⁵ faces on modern GPUs) that refit
  vs. rebuild bookkeeping isn't worth it.
- Buffers are allocated once at `BVH(max_primitives=...)`; per-frame rebuild
  and queries do no allocation except the output pair tensor.
- Broadphase output is compacted via a single atomic counter; the pair count
  read-back is the one host sync per query.
- Everything is `float32` (`Scalar` in `cuda_common.cuh`); compiled with
  `--use_fast_math`.
- Force scatter uses `atomicAdd`, so results are deterministic only up to
  floating-point addition order (differences ~1e-7).

## Project layout

```
cucollide/
├── cucollide/
│   ├── __init__.py          public API re-exports
│   ├── bvh.py               BVH Python wrapper
│   ├── collider.py          MeshCollider + factories
│   ├── self_collision.py    SelfCollision
│   ├── ogc.py               OGC trust-region helpers (pure Python/torch)
│   └── _ext/
│       ├── __init__.py      prebuilt-binary loader with JIT fallback
│       └── sources/
│           ├── binding.cpp        pybind11 module
│           ├── cuda_common.cuh    Scalar, AABB, error macros
│           ├── bvh.{cu,cuh}       Karras LBVH build
│           ├── broadphase.cu      BVH traversal kernels (PT & EE)
│           ├── distance.cuh       d² + ∂d²/∂x primitives (PT & EE, all regions)
│           ├── ipc_force.cu       barrier force kernels (one/two-sided)
│           ├── dmin.cu            per-primitive min-distance kernels (OGC)
│           └── closest_point.cu   closest-face signed distance + normal
├── docs/                    mesh format, algorithms, API reference
├── examples/                runnable demos
├── tests/                   corner-case & numerical test suite
├── setup.py, pyproject.toml
└── README.md, README_zh.md, LICENSE
```

## Known limitations

- **CUDA only** — no CPU fallback; all inputs must live (or be movable) on one GPU.
- **float32 only** — `d_hat` below ~1e-4 world units approaches float precision
  limits in `(d² − d_hat²)`; keep your scene scale ~O(1).
- **No CCD** — penalty forces can be tunneled through by large per-step motion
  (use OGC truncation or smaller steps).
- **F ≥ 2 faces** required per mesh (LBVH needs ≥ 1 internal node); an
  effectively single-triangle collider can be padded with a distant dummy
  triangle (see `tests/test_corners.py`).
- Kernels run on the **default CUDA stream** and the extension is not
  thread-safe per `BVH` instance; see [docs/api.md](docs/api.md#concurrency).
- Friction is out of scope; the force is purely a normal-direction barrier.

For a full pre-release review — confirmed defects, their severity, and
ready-to-apply fixes (default-stream/multi-GPU, near-parallel-edge and
degenerate-triangle numerics, raw-kernel index validation, packaging) — see
[KNOWN_ISSUES.md](KNOWN_ISSUES.md). The high-level `MeshCollider` /
`SelfCollision` / `BVH` paths validate mesh indices and raise catchable
exceptions on CUDA errors; the remaining items mostly affect the raw
`cucollide._ext.*` kernels and non-default streams / multi-GPU.

## References

- M. Li et al., *Incremental Potential Contact: Intersection- and
  Inversion-free, Large-Deformation Dynamics*, SIGGRAPH 2020.
- T. Karras, *Maximizing Parallelism in the Construction of BVHs, Octrees, and
  k-d Trees*, HPG 2012.
- A. Chen et al., *Offset Geometric Contact*, SIGGRAPH 2025.
- [IPC Toolkit](https://github.com/ipc-sim/ipc-toolkit) — reference for the
  distance-type classification and gradient formulas.

## License

[MIT](LICENSE)
