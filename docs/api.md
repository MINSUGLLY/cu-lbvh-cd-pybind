# API reference

`cucollide` is a **collision-detection** toolkit: build an LBVH over a triangle
mesh, then query points or another mesh against it for distances, penetration
(signed distance), and broadphase candidate pairs — all as GPU tensors.

Top-level exports (`import cucollide`):

```python
BVH, MeshCollider, enumerate_unique_edges,
compute_pt_dmin, compute_ee_dmin, compute_pt_dmin_face_side, compute_pt_signed_distance
```

`cucollide.__version__ == "0.2.0"`.

Conventions used below:

- **`N`** query points, **`E`** query edges, **`F_q`** query faces
- **`V`** mesh vertices, **`F`** mesh faces, **`E_m`** mesh edges
- "float" = `float32` CUDA tensor, "int" = `int32` CUDA tensor. The high-level
  Python layer (`MeshCollider`, `BVH`) auto-converts dtype/device and calls
  `.contiguous()`; the raw `cucollide._ext.*` kernels do **not** — they raise on
  wrong dtype/device/contiguity.
- `radius` (broadphase AABB inflation) and `r_search` (narrow-phase search /
  sentinel distance) are in **world units**.

---

## MeshCollider

A triangle mesh (rest pose + per-frame pose state) with a face BVH and an
internal edge BVH. It answers narrow-phase detection queries against the mesh:
unsigned point→mesh distance, signed distance + outward normal, edge→mesh-edge
distance, face-side distance, and raw broadphase candidate pairs.

```python
MeshCollider(verts, faces, device="cuda")
```

| arg | type | meaning |
|---|---|---|
| `verts` | `[V, 3]` float | rest-pose vertices |
| `faces` | `[F, 3]` int, `F ≥ 2` | triangles (BVH requires ≥ 2) |
| `device` | str | target CUDA device (default `"cuda"`) |

Face indices are range-checked against `V` at construction (out-of-range indices
would cause an illegal memory access in the kernels) → `ValueError` if invalid.

### Pose

```python
collider.set_pose(transform=T)   # [4, 4] rigid transform applied to REST verts
collider.set_pose(verts=V)       # [V, 3] explicit current positions
collider.translate(c)            # shortcut: cur = rest + c  (absolute, not cumulative)
```

Exactly one of `transform` / `verts` must be given to `set_pose`. Both
`set_pose(transform=...)` and `translate` are **absolute with respect to the
rest pose** — calling `translate(c)` twice leaves the collider at `rest + c`,
not `rest + 2c`. The face BVH (and, lazily, the edge BVH) is rebuilt on the next
query after any pose change.

### Distance queries

```python
dmin = collider.query_distance(points, r_search=0.05, max_pairs=None)   # [N] float
```

Per-point **unsigned** min point-triangle distance to the closest mesh face
within `r_search`. Points with no face within `r_search` return exactly
`r_search` (the sentinel).

```python
dmin = collider.query_edge_distance(edge_points, edges, r_search=0.05, max_pairs=None)  # [E] float
```

Per-query-edge **unsigned** min edge-edge distance to the closest mesh edge
within `r_search` (sentinel `r_search` if none).

- `edge_points` — `[P, 3]` positions the `edges` index into.
- `edges` — `[E, 2]` int indices into `edge_points`.

Raises `ValueError` if the mesh has fewer than 2 edges (no edge BVH to query).

```python
dmin_t = collider.query_face_distance(query_verts, query_faces, r_search=0.05, max_pairs=None)  # [F_q] float
```

Face-side unsigned distance: per query-mesh face, the minimum point-triangle
distance from **this** mesh's vertices to that face (sentinel `r_search` if
none). This complements `query_distance` (query points vs mesh faces): it
catches the case where one of this mesh's sharp vertices slides over a query face
without any query vertex coming close. A transient BVH over `query_faces` is
rebuilt each call (the query mesh may deform); `query_faces` must have `F_q ≥ 2`.

```python
sd, normal, face_id = collider.query_signed_distance(points, r_search=0.05, max_pairs=None)
```

Per query point within `r_search` of any mesh face: the **signed** distance to
the closest face's plane (positive on the outward side of the CCW-oriented face,
negative inside) and the unit outward normal.

- `sd` — `[N]` float (negative = inside, positive = outside).
- `normal` — `[N, 3]` float, unit outward CCW normal.
- `face_id` — `[N]` int, winning face id.

Points with no face within `r_search` get `(+inf, (0,0,0), -1)`. Signed distance
requires a consistently CCW-wound, outward-oriented mesh (see
[mesh_format.md](mesh_format.md)); on inconsistent winding the sign is
unreliable. Note the distance is to the winning face's *plane* — near sharp
features (closest feature is a vertex or edge) it underestimates the true
distance, so treat it as a penetration signal, not an exact SDF.

### Broadphase

```python
pairs = collider.query_candidate_pairs(points, radius, max_pairs=None)   # [M, 2] int
```

Raw broadphase: `(point_idx, face_idx)` candidate pairs whose face AABB
(inflated by `radius`) overlaps the query point. A superset of the true
close-contact set — narrow-phase distance kernels recompute exact distances, so
false positives cost time, never correctness.

### Misc

```python
collider.verts            # [V, 3] current positions (property, read-only view)
collider.faces            # [F, 3] int (property)
collider.mesh_edges()     # [E_m, 2] int deduplicated, canonicalized edges
```

### Usage

```python
import torch, cucollide

verts = ...  # [V, 3] float32 cuda
faces = ...  # [F, 3] int32 cuda, F >= 2
collider = cucollide.MeshCollider(verts, faces)

pts = torch.rand(1000, 3, device="cuda")
d   = collider.query_distance(pts, r_search=0.05)        # [1000] unsigned distance
sd, n, fid = collider.query_signed_distance(pts, r_search=0.05)
inside = sd < 0                                            # penetrating points
```

Mesh generation and file loading live in the caller — `cucollide` takes plain
`(verts, faces)` tensors. Any source works (`trimesh`, `open3d`, `pytorch3d`,
your own loader); e.g. `trimesh.load(path, force="mesh")` → `MeshCollider(v, f)`.

---

## enumerate_unique_edges

```python
edges = enumerate_unique_edges(faces)   # [F, 3] int -> [E, 2] int
```

Extract unique undirected edges from triangle indices. Each output row is
canonicalized (`edges[i, 0] < edges[i, 1]`) and deduplicated. `MeshCollider`
uses this internally to derive its edge set; it is exported for callers who need
the same edges on the query side (e.g. to feed `query_edge_distance`).

---

## BVH (low level)

```python
bvh = BVH(max_primitives)      # allocates all device buffers once
bvh.build(pos, faces)          # rebuild (per frame); faces.shape[0] <= max_primitives
```

- `pos [V, 3]` float, `faces [F, 3]` int — auto dtype conversion, must be CUDA.
  Face indices are range-checked against `V` (raises `ValueError` if out of
  range, which would otherwise be an illegal memory access in the kernel).
- To build an **edge BVH**, pass degenerate faces `[a, b, b]`; the leaf AABB
  collapses to the edge AABB and leaf id == edge id.

```python
pairs = bvh.query_candidate_pairs(query_pos, radius, max_pairs=None)
# query_pos: [N, 3] point positions.
# -> [M, 2] int (point_idx, face_idx); face AABBs inflated by radius.

pairs = bvh.query_edge_edge_pairs(query_edge_pos, radius, max_pairs=None)
# query_edge_pos: [N, 2, 3] endpoint positions.
# -> [M, 2] int (query_edge_idx, leaf_idx); leaf AABBs inflated by radius.
```

Both default `max_pairs` to `max(1024, 64 · num_queries)` and raise
`RuntimeError` if more hits are produced than the cap — catch and retry with a
larger cap. A BVH built over `< 2` primitives returns empty pair sets.

```python
bvh.scene_aabb()       # [6] float32 CPU: (min_x, min_y, min_z, max_x, max_y, max_z)
bvh.max_stack_size     # tree depth measured on the last build (>= 1)
bvh.num_faces          # primitive count of the last build
bvh.max_primitives     # allocation cap
bvh.raw                # underlying pybind handle
```

**Footgun:** `query_edge_edge_pairs` on a BVH built over faces (not `[a,b,b]`
edges) happily returns pair ids that are *face* ids; nothing checks which flavor
the BVH holds. `MeshCollider` manages this for you.

---

## Low-level distance kernels (`cucollide._ext`, re-exported at top level)

All take broadphase `pairs` and return unsigned distances initialized to the
sentinel `r_init`; a primitive with no pair keeps `r_init` exactly. All tensors
must be `float32`/`int32`, CUDA, contiguous — these raw kernels do **no**
conversion.

```python
compute_pt_dmin(query_pos, mesh_pos, mesh_faces, pairs,
                num_query_verts, r_init)                      # -> [N] float
```
Per query vertex, `atomicMin` of the exact point-triangle distance over all
`(query_v, mesh_f)` pairs.

```python
compute_ee_dmin(query_pos, query_edges, mesh_pos, mesh_edges, pairs,
                num_query_edges, r_init)                      # -> [E] float
```
Per query edge, `atomicMin` of the exact edge-edge distance over all
`(query_e, mesh_e)` pairs.

```python
compute_pt_dmin_face_side(mesh_pos, query_pos, query_faces, pairs,
                          num_query_faces, r_init)            # -> [F_q] float
```
Per query face, `atomicMin` of the exact point-triangle distance from the mesh's
vertices to that face. Pairs come from a broadphase of the mesh verts against
the query-face BVH.

```python
compute_pt_signed_distance(query_pos, mesh_pos, mesh_faces, pairs,
                           num_query_verts)  # -> (sd [N], normal [N, 3], face_id [N])
```
Per query vertex, the closest-face point-triangle signed distance (positive
outside, negative inside) and unit outward CCW normal. Vertices with no pair get
`(+inf, (0,0,0), -1)`.

### Usage

```python
from cucollide import BVH, compute_pt_dmin

bvh = BVH(max_primitives=faces.shape[0])
bvh.build(mesh_pos, faces)                     # float32 / int32 cuda
pairs = bvh.query_candidate_pairs(query_pos, radius=0.05)
dmin  = compute_pt_dmin(query_pos, mesh_pos, faces, pairs,
                        num_query_verts=query_pos.shape[0], r_init=0.05)
```

---

## Concurrency

- Kernels are launched on the **legacy default CUDA stream**, not torch's
  current stream. Under plain eager PyTorch (which also uses the default stream)
  this is fine; if you wrap calls in `torch.cuda.Stream()` / CUDA graphs, insert
  explicit synchronization around cucollide calls.
- A `BVH` (and therefore `MeshCollider`) instance is **not thread-safe**:
  `build` and queries share device buffers. Use one instance per thread, or
  lock.
- Broadphase queries do one device-to-host copy of the pair count → an implicit
  sync point per query.

## Error handling

- Python-layer and pybind-layer argument errors raise `ValueError` /
  `RuntimeError` (`TORCH_CHECK`).
- Pair-buffer overflow raises `RuntimeError` with the produced count in the
  message.
- Out-of-range face/edge indices are caught by the Python layer and raised as
  `ValueError`. If you call the raw `_ext` kernels directly with bad indices, a
  CUDA `illegal memory access` inside the kernel **aborts the process** — validate
  untrusted mesh indices first (see [mesh_format.md](mesh_format.md)).
