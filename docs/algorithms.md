# Algorithms

An end-to-end `compute_force` call runs four GPU stages:

```
positions ─► 1. LBVH build ─► 2. broadphase ─► 3. exact distance ─► 4. barrier force
             (bvh.cu)          (broadphase.cu)   (distance.cuh)       (ipc_force.cu)
```

## 1. LBVH construction (`bvh.cu`)

Per `build(pos, faces)` call, five kernels / device passes:

1. **Primitive AABBs** — one thread per face; the box absorbs both `pos` and
   `pos_pred` (swept AABB for CCD-style use; the Python wrapper passes them
   equal), plus a fixed 1e-4 margin.
2. **Scene AABB** — `cub::DeviceReduce` over primitive AABBs.
3. **Morton codes** — AABB centers normalized to the scene box, quantized to
   10 bits/axis, interleaved to 30-bit codes (`expandBits`).
4. **Radix sort** — `cub::DeviceRadixSort::SortPairs` on (code, primitive id).
5. **Topology** ([Karras 2012](https://research.nvidia.com/publication/2012-06_maximizing-parallelism-construction-bvhs-octrees-and-k-d-trees)) —
   one thread per internal node determines its range/split from common prefix
   lengths of the sorted codes. Duplicate Morton codes are disambiguated by
   appending the primitive index below the code (`mergeIdx`), which guarantees
   strictly increasing keys — degenerate scenes (all-equal codes) still build
   a valid (if unbalanced) tree.
6. **AABB refit** (`k_MergeUp`) — one thread per leaf walks toward the root;
   at each internal node the first-arriving child thread stores its AABB and
   retires, the second merges both and continues (atomicMax on a per-node
   flag). The same flags accumulate tree depth, exposed as `max_stack_size()`.

Nodes are 64-byte aligned (`BVHNode64`): child indices + fence + both child
AABBs in one cache line; bit 31 of a child index marks a leaf, whose payload
is the position in the sorted-primitive array (`getObjIDs()` maps back to the
original face id).

All buffers are sized once at `init(max_primitives)`; rebuilds reuse them, so
a per-frame `build()` performs no allocation.

## 2. Broadphase (`broadphase.cu`)

One thread per query primitive, iterative stack traversal (depth 64):

- `query_candidate_pairs(query_pos, d_hat, max_pairs)` — point vs. face-AABB,
  the AABB inflated by `d_hat`. Emits `(vertex_id, face_id)`.
- `query_edge_edge_pairs(query_edge_pos, d_hat, max_pairs)` — the query edge's
  AABB vs. leaf AABB (leaves are collider edges via the `[a, b, b]` trick).
  Emits `(query_edge_id, collider_edge_id)`.

Hits are compacted with a global `atomicAdd`; if the count exceeds
`max_pairs`, extra hits are counted but not written, and the host raises so
callers can retry with a larger cap. Broadphase output is a superset of the
true active set — stage 3/4 recompute exact distances, so false positives
cost time, never correctness.

## 3. Exact distances (`distance.cuh`)

Squared distances `d²` and analytic gradients `∂d²/∂x` for both IPC stencils,
following the IPC Toolkit's region classification:

- **Point–triangle**: classify the closest feature (3 vertex regions, 3 edge
  regions, interior) with edge-plane parameter tests, then dispatch to
  point-point / point-line / point-plane primitives.
- **Edge–edge**: 9 regions (4 vertex-vertex, 4 vertex-edge, 1 interior)
  via the segment-segment closest-point parameterization, with a dedicated
  near-parallel branch (cross-product threshold 1e-20 relative).

Gradients are returned as 12 floats over the 4 stencil vertices
(`(p, t0, t1, t2)` or `(ea0, ea1, eb0, eb1)`), assembled from the primitive
gradients by a slot map. Degenerate inputs (zero-length edges, zero-area
triangles) fall through to lower-order primitives via ~1e-16 denominator
guards.

## 4. IPC barrier force (`ipc_force.cu`)

For each candidate pair with `d² < d_hat²`:

```
B(d²)  = -κ (d² − d_hat²)² log(d² / d_hat²)          (energy)
B'(d²) = -κ [2(d² − d_hat²) log(d²/d_hat²) + (d² − d_hat²)²/d²]
F_v    = −B'(d²) · ∂d²/∂x_v                           (per stencil vertex)
```

`B` is C² at the `d = d_hat` cutoff and → ∞ as `d → 0`. `d²` is clamped at
1e-12 so penetrating-to-zero configurations produce large-but-finite forces.

Scatter policy:

| kernel | stencil slots scattered | use |
|---|---|---|
| `compute_ipc_force` | query vertex only (slot 0) | cloth vs. kinematic collider (PT) |
| `compute_ipc_ee_force` | garment edge endpoints (slots 0, 1) | cloth vs. kinematic collider (EE) |
| `compute_ipc_pt_force_self` | all 4 | self-collision (PT), Newton's 3rd law |
| `compute_ipc_ee_force_self` | all 4 | self-collision (EE), Newton's 3rd law |

For the self-collision kernels the caller must pre-filter pairs (done by
`SelfCollision` in Python): PT drops pairs where the vertex belongs to the
face; EE drops pairs sharing a vertex and dedups `(a,b)/(b,a)` to `a < b`.

## OGC trust region (`dmin.cu`, `closest_point.cu`, `ogc.py`)

Implements the displacement bound from *Offset Geometric Contact*
(Chen et al., SIGGRAPH 2025): if the current state is penetration-free and
every vertex moves less than `b[v] = γ_p · dmin[v]` with `γ_p < 0.5`, the next
state is also penetration-free.

- `MeshCollider.query_dmin(...)` → per-vertex PT dmin, per-edge EE dmin, and
  per-face reverse-PT dmin (collider vertices vs. cloth faces — catches a
  cloth face sliding over a sharp collider vertex). Implemented as
  atomic-min of exact distances over broadphase pairs, sentinel `r_search`.
- `compute_ogc_bound(...)` aggregates the three fields to vertices
  (scatter-min over incidence) and multiplies by `γ_p`.
- `truncate_displacement(...)` isotropically rescales `X_next − X_curr` to the
  bound.
- `MeshCollider.query_signed_distance()` + `project_out_of_collider(...)`
  handle the recovery case (a kinematic collider stepping *through* cloth):
  closest collider face per vertex (atomic-min on a packed
  `(d², face_id)` uint64), signed plane distance + outward CCW normal, and a
  push to the `γ_offset` shell.

## Numerical characteristics

- All math is `float32`, compiled with `--use_fast_math`.
- Force accumulation via `atomicAdd` → run-to-run bitwise reproducibility is
  not guaranteed (addition-order differences ~1e-7 relative).
- Gradient formulas are validated against central finite differences in the
  test suite / review harness; classifier regions are exercised one-by-one in
  `tests/test_corners.py` (sections C and D).
