# Algorithms

`cucollide` performs collision **detection** — distances and penetration between
a query (points or another mesh) and a triangle mesh. A distance query runs
three GPU stages:

```
positions ─► 1. LBVH build ─► 2. broadphase ─► 3. exact distance / signed distance
             (bvh.cu)          (broadphase.cu)   (distance.cuh, dmin.cu, closest_point.cu)
```

The output is per-primitive distances (or a signed distance + normal).

## 1. LBVH construction (`bvh.cu`)

Per `build(pos, faces)` call, five kernels / device passes:

1. **Primitive AABBs** — one thread per face; the box absorbs both `pos` and
   `pos_pred` (a swept AABB slot; the Python wrapper passes them equal for a
   static mesh), plus a fixed 1e-4 margin.
2. **Scene AABB** — `cub::DeviceReduce` over primitive AABBs.
3. **Morton codes** — AABB centers normalized to the scene box, quantized to
   10 bits/axis, interleaved to 30-bit codes (`expandBits`).
4. **Radix sort** — `cub::DeviceRadixSort::SortPairs` on (code, primitive id).
5. **Topology** ([Karras 2012](https://research.nvidia.com/publication/2012-06_maximizing-parallelism-construction-bvhs-octrees-and-k-d-trees)) —
   one thread per internal node determines its range/split from common prefix
   lengths of the sorted codes. Duplicate Morton codes are disambiguated by
   appending the primitive index below the code (`mergeIdx`), which guarantees
   strictly increasing keys — degenerate scenes (all-equal codes) still build a
   valid (if unbalanced) tree.
6. **AABB refit** (`k_MergeUp`) — one thread per leaf walks toward the root; at
   each internal node the first-arriving child thread stores its AABB and
   retires, the second merges both and continues (atomicMax on a per-node flag).
   The same flags accumulate tree depth, exposed as `max_stack_size()`.

Nodes are 64-byte aligned (`BVHNode64`): child indices + fence + both child
AABBs in one cache line; bit 31 of a child index marks a leaf, whose payload is
the position in the sorted-primitive array (`getObjIDs()` maps back to the
original face id).

All buffers are sized once at `init(max_primitives)`; rebuilds reuse them, so a
per-frame `build()` performs no allocation. The Karras topology is verified
correct.

## 2. Broadphase (`broadphase.cu`)

One thread per query primitive, iterative stack traversal (depth 64):

- `query_candidate_pairs(query_pos, radius, max_pairs)` — point vs. face-AABB,
  the AABB inflated by `radius`. Emits `(point_id, face_id)`.
- `query_edge_edge_pairs(query_edge_pos, radius, max_pairs)` — the query edge's
  AABB vs. leaf AABB (leaves are mesh edges via the `[a, b, b]` degenerate-face
  trick). Emits `(query_edge_id, mesh_edge_id)`.

Hits are compacted with a global `atomicAdd`; if the count exceeds `max_pairs`,
extra hits are counted but not written, and the host raises so callers can retry
with a larger cap. Broadphase output is a **superset** of the true close-contact
set — stage 3 recomputes exact distances, so false positives cost time, never
correctness.

## 3. Exact distances (`distance.cuh`)

Squared distances `d²` for both contact stencils, using a standard region
classification (a distance-type classifier that picks which sub-feature is
closest):

- **Point–triangle**: classify the closest feature (3 vertex regions, 3 edge
  regions, interior) with edge-plane parameter tests, then dispatch to
  point-point / point-line / point-plane primitives.
- **Edge–edge**: 9 regions (4 vertex-vertex, 4 vertex-edge, 1 interior) via the
  segment-segment closest-point parameterization, with a dedicated near-parallel
  branch (cross-product threshold 1e-20 relative).

Degenerate inputs (zero-length edges, zero-area triangles) fall through to
lower-order primitives via ~1e-16 denominator guards. The distance-type
classifier and the underlying distance primitives are verified correct.

## 4. Distance reduction (`dmin.cu`, `closest_point.cu`)

The narrow-phase kernels reduce broadphase pairs to per-primitive results:

- **`compute_pt_dmin`** — per query vertex, `atomicMin` of the exact
  point-triangle distance over its `(query_v, mesh_f)` pairs. Result is
  initialized to the sentinel `r_init`; a vertex with no candidate keeps
  `r_init`. Used by `MeshCollider.query_distance`.
- **`compute_ee_dmin`** — per query edge, `atomicMin` of the exact edge-edge
  distance over its `(query_e, mesh_e)` pairs. Used by
  `MeshCollider.query_edge_distance`.
- **`compute_pt_dmin_face_side`** — per query face, `atomicMin` of the exact
  point-triangle distance from the *mesh's* vertices to that face (the reverse
  direction — catches a sharp mesh vertex sliding over a query face without any
  query vertex coming close). Used by `MeshCollider.query_face_distance`.

Together the point-triangle, edge-edge, and face-side reductions cover every
contact primitive between two triangle meshes.

## 5. Signed distance / penetration (`closest_point.cu`)

`compute_pt_signed_distance` (used by `MeshCollider.query_signed_distance`)
answers "is this point inside the mesh, and how deep":

1. **Pair pass** — for each `(query_v, mesh_f)` pair, `atomicMin` on a packed
   `(d², face_id)` `uint64` to find the closest face per query vertex.
2. **Vertex pass** — recover the signed *plane* distance to the winning face
   (positive on the outward side of the CCW-oriented face, negative inside) and
   the unit outward normal.

Vertices with no candidate within the broadphase radius receive
`(sd = +inf, normal = (0,0,0), face_id = -1)`.

Winding matters here and only here: the sign follows the counter-clockwise
face orientation, so the mesh must be consistently CCW-wound and outward-oriented
for the sign to be meaningful (see [mesh_format.md](mesh_format.md)). Because the
distance is measured to the winning face's *plane*, it underestimates near sharp
features (where the closest feature is a vertex or edge) — it is a penetration
signal, not an exact signed-distance field.

## Numerical characteristics

- All math is `float32`, compiled with `--use_fast_math`.
- Distance reductions use `atomicMin`, which is order-independent — the min is
  the same regardless of pair processing order.
- The distance-type classifier regions are exercised one-by-one in
  `tests/test_corners.py` (sections C and D); the distance primitives are
  validated against reference values in the test suite / review harness.
