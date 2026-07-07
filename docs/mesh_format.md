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

The Python layer (`MeshCollider`, `SelfCollision`, `BVH`) auto-converts dtype
and device and calls `.contiguous()`, so passing a `float64` CPU tensor works —
at the cost of a copy per call. For per-frame hot paths, keep positions as
`float32` CUDA tensors up front. The raw pybind kernels (`cucollide._ext.*`)
do **not** convert; they raise on wrong dtype/device/contiguity.

## Faces

| Property | Requirement |
|---|---|
| shape | `[F, 3]`, triangles only |
| dtype | `int32` (auto-converted from `int64`, the torch default) |
| device | CUDA |
| count | **F ≥ 2** for anything that builds a BVH |
| indices | must be in `[0, V)` — **not validated**, see below |

Why `int32`: BVH nodes and pair buffers store 32-bit indices; 2³¹ primitives
is far beyond a realistic single-mesh workload, and half the index bandwidth
matters in traversal. The auto-conversion in the Python layer means torch's
`int64` convention still "just works".

Why F ≥ 2: an LBVH with one leaf has zero internal nodes and no root to
traverse; the broadphase returns empty for `num_faces < 2` rather than
special-casing. To collide against a single triangle, pad with a dummy
triangle far away (see `_single_triangle_pad` in `tests/test_corners.py`).

**Out-of-range indices are not validated** anywhere down the stack — a face
index ≥ V reads out-of-bounds device memory and produces garbage or a CUDA
`illegal memory access` (which aborts the process, not a Python exception).
Validate untrusted meshes on the caller side:

```python
assert faces.min() >= 0 and faces.max() < verts.shape[0]
```

## Edges

`[E, 2]` integer tensor, each row `(a, b)` indexing vertices.

- Collider-side edges are derived internally:
  `enumerate_unique_edges(faces)` returns deduplicated, canonicalized
  (`a < b`) undirected edges.
- Cloth/garment-side edges are supplied by the caller (so you can subset them,
  e.g. boundary-only).
- The edge BVH reuses the triangle BVH builder by encoding each edge `(a, b)`
  as a degenerate face `[a, b, b]` — the leaf AABB collapses to the edge AABB
  and leaf id == edge id. `MeshCollider` / `SelfCollision` do this for you;
  only the low-level `BVH` API exposes it.

## Topology assumptions

| Property | Requirement |
|---|---|
| manifoldness | **not required** — triangle soups are fine |
| watertightness | not required |
| winding / normals | see below |
| degenerate (zero-area) triangles | tolerated: distance/gradient primitives guard denominators with ~1e-16 epsilons; a zero-length edge degrades to point-point distance |
| duplicated faces | tolerated (each contributes force — effectively doubles κ locally) |

**Winding matters for exactly one feature.** Distances, broadphase, and
barrier forces are unsigned and winding-independent — the barrier pushes the
query point away from the closest feature from *whichever side it is on*.
Only `MeshCollider.query_signed_distance()` (→ `compute_pt_signed_distance`,
used for penetration recovery) interprets counter-clockwise winding as
"outward normal"; on meshes with inconsistent winding its sign is unreliable.
`trimesh.load(...)`-loaded watertight meshes are typically consistent; run
`mesh.fix_normals()` when unsure.

## Units and scale

Everything is in world units: `d_hat` (barrier activation distance),
`r_search` (dmin search radius), returned distances, and forces.

Practical float32 guidance:

- Keep the scene at O(1) scale (e.g. meters for garments on bodies).
- `d_hat` is typically 1e-3 … 1e-2 × scene size. Below ~1e-4 the barrier term
  `(d² − d_hat²)` runs into float32 cancellation (d² ~ 1e-8).
- The BVH quantizes Morton codes to 10 bits/axis of the scene AABB; extremely
  elongated scenes degrade BVH quality (correctness is unaffected — worst case
  is slower traversal).

## File formats

The core API is tensor-only by design. One convenience loader is provided:

```python
make_collider_from_obj(path, kappa, d_hat)   # requires trimesh
```

`trimesh.load(..., force="mesh", process=False)` handles OBJ/PLY/STL/GLB etc.;
anything trimesh can load as a `Trimesh` becomes a collider. For everything
else, load however you like and pass `(verts, faces)` tensors.

## Design assessment (why this format)

Compared with peer GPU libraries:

- **tensor-in/tensor-out** matches `pytorch3d` / `kaolin` conventions and is
  the right call for a PyTorch extension — no forced file I/O, no wrapper
  class to learn, zero-copy integration with learning pipelines.
- **triangles-only** matches every GPU collision library (warp, cubvh,
  pytorch3d); quads/polygons should be triangulated by the loader
  (`trimesh` does this automatically).
- **`int32` faces with auto-conversion** is a pragmatic middle ground between
  torch's `int64` convention and GPU index bandwidth.
- **No batching** (single mesh per call) is the main divergence from
  pytorch3d-style batched APIs — acceptable for simulation workloads where one
  scene is simulated at a time; batch by looping or fusing meshes with index
  offsets.
