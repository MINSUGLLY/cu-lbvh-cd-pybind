# Mesh format specification

`cucollide` deliberately has **no mesh class**. Every API takes plain tensors,
so any mesh library (trimesh, open3d, pytorch3d, your own loader) plugs in with
one line. This document is the contract.

## Vertices

| Property | Requirement |
|---|---|
| shape | `[V, 3]` |
| dtype | `float32` (kernels are float-only) |
| device | CUDA |
| layout | contiguous |

The Python layer (`MeshCollider`, `BVH`) auto-converts dtype and device and
calls `.contiguous()`, so passing a `float64` CPU tensor works — at the cost of a
copy per call. For per-frame hot paths, keep positions as `float32` CUDA tensors
up front. The raw pybind kernels (`cucollide._ext.*`) do **not** convert; they
raise on wrong dtype/device/contiguity.

## Faces

| Property | Requirement |
|---|---|
| shape | `[F, 3]`, triangles only |
| dtype | `int32` (auto-converted from `int64`, the torch default) |
| device | CUDA |
| count | **F ≥ 2** for anything that builds a BVH |
| indices | must be in `[0, V)` — validated by the Python layer, see below |

Why `int32`: BVH nodes and pair buffers store 32-bit indices; 2³¹ primitives is
far beyond a realistic single-mesh workload, and half the index bandwidth
matters in traversal. The auto-conversion in the Python layer means torch's
`int64` convention still "just works".

Why F ≥ 2: an LBVH needs at least one internal node, so a single-leaf tree has
no root to traverse; the broadphase returns empty for `num_faces < 2` rather
than special-casing. To collide against a single triangle, pad with a dummy
triangle far away (see `_single_triangle_pad` in `tests/test_corners.py`).

**Out-of-range indices** dereference out-of-bounds device memory in the kernels
— an illegal memory access that poisons the whole CUDA context (the process must
restart), or a silent garbage read. The high-level `MeshCollider` and `BVH`
Python wrappers range-check indices on every mesh input and raise a clear
`ValueError`. The raw `cucollide._ext.*` kernels do **not** — validate untrusted
meshes yourself before calling them directly:

```python
assert faces.min() >= 0 and faces.max() < verts.shape[0]
```

## Edges

`[E, 2]` integer tensor, each row `(a, b)` indexing vertices.

- Mesh-side edges are derived internally: `enumerate_unique_edges(faces)` returns
  deduplicated, canonicalized (`a < b`) undirected edges. `MeshCollider` exposes
  its own set via `mesh_edges()`.
- Query-side edges are supplied by the caller (so you can subset them, e.g.
  boundary-only) to `query_edge_distance`.
- The edge BVH reuses the triangle BVH builder by encoding each edge `(a, b)` as
  a degenerate face `[a, b, b]` — the leaf AABB collapses to the edge AABB and
  leaf id == edge id. `MeshCollider` does this for you; only the low-level `BVH`
  API exposes it.

## Topology assumptions

| Property | Requirement |
|---|---|
| manifoldness | **not required** — triangle soups are fine |
| watertightness | not required (only affects signed-distance sign near open boundaries) |
| winding / normals | see below |
| degenerate (zero-area) triangles | tolerated: distance primitives guard denominators with ~1e-16 epsilons; a zero-length edge degrades to point-point distance |
| duplicated faces | tolerated (each is just another BVH primitive) |

**Winding matters for exactly one feature.** Distances and broadphase are
unsigned and winding-independent — they report the distance to the closest
feature from *whichever side* the query is on. Only
`MeshCollider.query_signed_distance()` (→ `compute_pt_signed_distance`)
interprets counter-clockwise winding as "outward normal"; on meshes with
inconsistent winding its sign is unreliable. `trimesh.load(...)`-loaded
watertight meshes are typically consistent; run `mesh.fix_normals()` when unsure.

## Units and scale

Everything is in world units: `radius` (broadphase AABB inflation), `r_search`
(narrow-phase search radius and sentinel distance), and the returned distances.

Practical float32 guidance:

- Keep the scene at O(1) scale (e.g. meters).
- `r_search` / `radius` are typically 1e-3 … 1e-1 × scene size. Very small
  search radii on a large scene run into float32 precision near the sentinel.
- The BVH quantizes Morton codes to 10 bits/axis of the scene AABB; extremely
  elongated scenes degrade BVH quality (correctness is unaffected — worst case is
  slower traversal).

## File formats

The API is tensor-only by design — there is no built-in file I/O. Load a mesh
however you like and pass `(verts, faces)` tensors:

```python
import trimesh, torch
from cucollide import MeshCollider

m = trimesh.load("mesh.obj", force="mesh")           # OBJ/PLY/STL/GLB/...
v = torch.tensor(m.vertices, dtype=torch.float32)
f = torch.tensor(m.faces, dtype=torch.int32)
collider = MeshCollider(v, f)
```

`trimesh`, `open3d`, `pytorch3d`, or your own loader all work — anything that
yields vertex and triangle arrays.

## Design assessment (why this format)

Compared with peer GPU libraries:

- **tensor-in/tensor-out** matches `pytorch3d` / `kaolin` conventions and is the
  right call for a PyTorch extension — no forced file I/O, no wrapper class to
  learn, zero-copy integration with learning pipelines.
- **triangles-only** matches every GPU collision library (warp, cubvh,
  pytorch3d); quads/polygons should be triangulated by the loader (`trimesh` does
  this automatically).
- **`int32` faces with auto-conversion** is a pragmatic middle ground between
  torch's `int64` convention and GPU index bandwidth.
- **No batching** (single mesh per call) is the main divergence from
  pytorch3d-style batched APIs — acceptable for one-scene-at-a-time workloads;
  batch by looping or by fusing meshes with index offsets.
