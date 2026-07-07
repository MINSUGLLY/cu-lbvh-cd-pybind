# cucollide

**GPU LBVH broadphase + narrow-phase point-triangle / edge-edge distance +
signed-distance (penetration) queries for PyTorch tensors. Detection only.**

`cucollide` is a self-contained CUDA extension for **general mesh
collision-detection**. It builds a linear BVH (LBVH) over a triangle mesh
entirely on the GPU, then queries points — or another mesh — against it for:

- unsigned **point-triangle** distance,
- unsigned **edge-edge** distance,
- **signed distance** (penetration depth) with an outward surface normal, and
- raw broadphase candidate pairs.

Everything is tensor in / tensor out with no CPU↔GPU copies on the hot path.

[中文文档 (Chinese README)](README_zh.md)

## Features

- **Fast LBVH** ([Karras 2012](https://research.nvidia.com/publication/2012-06_maximizing-parallelism-construction-bvhs-octrees-and-k-d-trees)) —
  Morton-code radix sort + parallel topology build + bottom-up AABB refit.
  Rebuilt from scratch every call, so fully dynamic meshes are free.
- **Point-triangle distance** — for each query point, the minimum unsigned
  distance to any mesh face within a search radius (`query_distance`).
- **Signed distance + normal** — closest-face signed distance (negative inside,
  positive outside) plus the unit outward normal and winning face id, an
  SDF-like penetration query (`query_signed_distance`).
- **Edge-edge distance** — per query edge, the minimum unsigned distance to any
  mesh edge (`query_edge_distance`).
- **Face-side distance** — per query-mesh face, the minimum distance from *this*
  mesh's vertices to that face, catching sharp-vertex-vs-face contacts that the
  point-side query misses (`query_face_distance`).
- **Raw broadphase** — `(point, face)` and `(edge, edge)` candidate pairs
  straight from BVH traversal, compacted into an `[M, 2]` tensor
  (`query_candidate_pairs`).
- **Low-level BVH** — the bare `BVH` class (build, per-point / per-edge queries,
  scene AABB) and the narrow-phase distance kernels, for callers who want to
  bring their own filtering.
- **PyTorch-native** — tensors in, tensors out; drops straight into
  tensor pipelines.

## Installation

This project targets **CUDA 12.8 + PyTorch cu128** on modern GPUs. In
particular, RTX 5090 / `sm_120` (Blackwell) requires **CUDA ≥ 12.8** and the
**torch cu128** wheels; older toolkits cannot emit `sm_120` code.

The recommended setup uses a conda environment for the CUDA 12.8 toolkit and a
compatible compiler, with torch and the pure-Python dependencies installed via
pip:

```bash
conda create -n cucollide -c conda-forge python=3.11
conda install -n cucollide -c nvidia -c conda-forge cuda-toolkit=12.8 gxx_linux-64=13

# use that env's python for the pip steps below
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install ninja trimesh pytest

# build + install the extension against your installed torch
TORCH_CUDA_ARCH_LIST=12.0 pip install . --no-build-isolation
```

- `--no-build-isolation` compiles against *your* installed torch instead of
  pulling a possibly-mismatched wheel.
- `TORCH_CUDA_ARCH_LIST=12.0` targets `sm_120` (RTX 5090 / Blackwell); adjust
  for other GPUs (e.g. `8.6` for Ampere, `8.9` for Ada, `9.0` for Hopper).
- `trimesh` is only used by the examples and tests, not the library itself
  (`cucollide` takes plain `(verts, faces)` tensors — load meshes yourself).

**JIT fallback (no install):** you can also copy the `cucollide/` package
directory into your project. On first import it JIT-compiles the CUDA sources
(1–3 min, cached in `~/.cache/torch_extensions` afterwards). Set
`CUCOLLIDE_FORCE_JIT=1` to skip the prebuilt binary and always JIT-compile from
source.

Verify:

```bash
python -c "import cucollide; print(cucollide.__version__)"   # 0.2.0
python tests/test_corners.py                                 # corner-case tests
```

## Quick start

```python
import torch
from cucollide import MeshCollider

# A collider is a triangle mesh: verts [V, 3] float, faces [F, 3] int (F >= 2).
collider = MeshCollider(verts, faces)                 # device="cuda"

# Update the pose per frame — a rigid 4x4 transform (absolute, vs rest)...
collider.set_pose(transform=T_4x4)
# ...or an explicit vertex override, or a pure translation:
# collider.set_pose(verts=deformed_verts)
# collider.translate(torch.tensor([0.0, 0.1, 0.0], device="cuda"))

# Unsigned point -> mesh distance for a cloud of query points [N, 3].
# Points with no face within r_search get r_search as a sentinel.
dist = collider.query_distance(points, r_search=0.05)         # [N] float32

# Signed distance (penetration) + outward normal + winning face id.
# sd < 0 means the point is inside the (CCW-wound) mesh.
sd, normal, face_id = collider.query_signed_distance(points, r_search=0.05)
inside = sd < 0                                                # [N] bool
```

Low-level path — bring your own broadphase filtering / kernels:

```python
from cucollide import BVH, compute_pt_dmin, compute_pt_signed_distance

bvh = BVH(max_primitives=faces.shape[0])
bvh.build(verts, faces)                                        # per frame
pairs = bvh.query_candidate_pairs(points, radius=0.05)         # [M, 2] (point, face)
dist  = compute_pt_dmin(points, verts, faces, pairs, points.shape[0], 0.05)
sd, normal, face_id = compute_pt_signed_distance(points, verts, faces, pairs, points.shape[0])
```

Runnable versions: [examples/](examples/).

## Mesh format

| Input | Shape / dtype | Notes |
|---|---|---|
| vertices | `[V, 3]` `float32` CUDA tensor | other dtypes/devices auto-converted by the Python layer |
| faces | `[F, 3]` `int32` CUDA tensor | triangles only; `int64` (torch default) auto-converted; **F ≥ 2** |
| edges | `[E, 2]` int tensor | derived internally via `enumerate_unique_edges`; pass your own for the query side |

Winding: consistent CCW (outward normals) is required **only** by
`query_signed_distance` — unsigned distances are winding-independent. Non-manifold
meshes and triangle soups are fine. `r_search` and all distances are in world
units.

## API overview

| Symbol | Purpose |
|---|---|
| `MeshCollider(verts, faces, device="cuda")` | high-level collider; `.set_pose()`, `.translate()`, `.query_distance()`, `.query_edge_distance()`, `.query_face_distance()`, `.query_signed_distance()`, `.query_candidate_pairs()`, `.mesh_edges()` |
| `BVH(max_primitives)` | raw LBVH; `.build()`, `.query_candidate_pairs()`, `.query_edge_edge_pairs()`, `.scene_aabb()` |
| `enumerate_unique_edges(faces)` | `[F, 3]` → deduplicated `[E, 2]` |
| `compute_pt_dmin` | low-level point-triangle min distance over candidate pairs |
| `compute_ee_dmin` | low-level edge-edge min distance over candidate pairs |
| `compute_pt_dmin_face_side` | low-level face-side point-triangle min distance |
| `compute_pt_signed_distance` | closest-face signed distance + normal + face id |

Query semantics (all on a `MeshCollider`, all distances in world units):

| Method | In | Out |
|---|---|---|
| `query_distance(points, r_search=0.05)` | `[N, 3]` points | `[N]` unsigned point→mesh distance (sentinel `r_search`) |
| `query_signed_distance(points, r_search=0.05)` | `[N, 3]` points | `(sd [N], normal [N, 3], face_id [N])`; no candidate → `(+inf, (0,0,0), -1)` |
| `query_edge_distance(edge_points, edges, r_search=0.05)` | `[P, 3]` + `[E, 2]` | `[E]` unsigned edge→mesh-edge distance; raises if mesh has < 2 edges |
| `query_face_distance(query_verts, query_faces, r_search=0.05)` | `[Vq, 3]` + `[Fq, 3]` (Fq ≥ 2) | `[Fq]` min distance from this mesh's verts to each query face |
| `query_candidate_pairs(points, radius)` | `[N, 3]` points | `[M, 2]` `(point_idx, face_idx)` broadphase pairs |

Full reference with shapes and semantics: [docs/api.md](docs/api.md).

## Performance notes

- The BVH is **fully rebuilt** per `build()` — an O(n) GPU pipeline that is
  cheap enough (sub-millisecond for 10⁴–10⁵ faces on modern GPUs) that refit
  vs. rebuild bookkeeping isn't worth it.
- Buffers are allocated once at `BVH(max_primitives=...)`; per-frame rebuild
  and queries do no allocation except the output tensor.
- Broadphase output is compacted via a single atomic counter; the pair count
  read-back is the one host sync per query.
- Everything is `float32` (`Scalar` in `cuda_common.cuh`); compiled with
  `--use_fast_math`.

## Project layout

```
cucollide/
├── cucollide/
│   ├── __init__.py          public API re-exports
│   ├── bvh.py               BVH Python wrapper
│   ├── collider.py          MeshCollider + factories
│   └── _ext/
│       ├── __init__.py      prebuilt-binary loader with JIT fallback
│       └── sources/
│           ├── binding.cpp        pybind11 module
│           ├── cuda_common.cuh    Scalar, AABB, error macros
│           ├── bvh.{cu,cuh}       Karras LBVH build
│           ├── broadphase.cu      BVH traversal kernels (PT & EE)
│           ├── distance.cuh       d² primitives (PT & EE, all regions)
│           ├── dmin.cu            per-primitive min-distance kernels
│           └── closest_point.cu   closest-face signed distance + normal
├── docs/                    mesh format, algorithms, API reference
├── examples/                runnable demos
├── tests/                   corner-case & numerical test suite
├── setup.py, pyproject.toml
└── README.md, README_zh.md, LICENSE
```

## Known limitations

- **CUDA only** — no CPU fallback; all inputs must live (or be movable) on one GPU.
- **float32 only** — `r_search` below ~1e-4 world units approaches float
  precision limits; keep your scene scale ~O(1).
- **F ≥ 2 faces** required per mesh (LBVH needs ≥ 1 internal node); an
  effectively single-triangle mesh can be padded with a distant dummy triangle
  (see `tests/test_corners.py`).
- `query_signed_distance` needs a **consistently CCW-wound, outward-oriented
  mesh**; the sign is undefined on non-manifold or inconsistently wound input.
- Kernels run on the **default CUDA stream** and the extension is not
  thread-safe per `BVH` instance; see [docs/api.md](docs/api.md#concurrency).
- **Multi-GPU / non-default streams** are not yet guarded — use one GPU on the
  default stream. The high-level `MeshCollider` / `BVH` paths validate mesh
  indices and raise catchable exceptions on CUDA errors.

## Verified facts

- **float32-only** (`Scalar` in `cuda_common.cuh`).
- **F ≥ 2** faces required — the LBVH needs at least one internal node; pad a
  single triangle with a far dummy triangle.
- CCW winding only matters for `query_signed_distance`.
- The Karras LBVH topology and all point-triangle / edge-edge distance-type
  classifiers and distance functions are verified correct.

## References

- T. Karras, *Maximizing Parallelism in the Construction of BVHs, Octrees, and
  k-d Trees*, HPG 2012.

## License

[MIT](LICENSE)
