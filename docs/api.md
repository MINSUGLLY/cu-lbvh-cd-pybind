# API reference

Conventions used below:

- **`N`** cloth/garment vertices, **`E_g`** garment edges, **`F_g`** garment faces
- **`V_c`** collider vertices, **`F_c`** collider faces, **`E_c`** collider edges
- "float" = `float32` CUDA tensor, "int" = `int32` CUDA tensor (the Python
  layer auto-converts dtype/device; the raw `cucollide._ext.*` kernels do not)
- `garment_*` naming is historical: read it as "the query/dynamic mesh".

---

## MeshCollider

One-sided collider: a triangle mesh (kinematic — receives no force) with a
face BVH, an internal edge BVH, and IPC force evaluation against query
vertices/edges.

```python
MeshCollider(rest_verts, faces, kappa, d_hat, device="cuda")
```

| arg | type | meaning |
|---|---|---|
| `rest_verts` | `[V_c, 3]` float | rest-pose vertices |
| `faces` | `[F_c, 3]` int, `F_c ≥ 2` | triangles |
| `kappa` | float | barrier stiffness κ |
| `d_hat` | float | activation distance (world units) |

### Pose

```python
collider.set_pose(transform=T)   # [4, 4] rigid transform applied to REST verts
collider.set_pose(verts=V)       # [V_c, 3] explicit current positions
collider.translate(c)            # shortcut: cur = rest + c  (absolute, not cumulative)
```

Note `set_pose(transform=...)` and `translate` are **absolute with respect to
the rest pose** — calling `translate(c)` twice leaves the collider at `rest + c`,
not `rest + 2c`. BVHs are lazily rebuilt on the next query after any pose change.

### Force

```python
force = collider.compute_force(garment_pos)                       # PT only
force = collider.compute_force(garment_pos, garment_edges=edges)  # PT + EE
```

Returns `[N, 3]` float force on the garment vertices (collider side absorbs
nothing). Zero rows outside the barrier zone.

### Distance queries (OGC helpers)

```python
dmin_v, dmin_eg, dmin_t = collider.query_dmin(
    garment_pos, garment_edges=None, garment_faces=None,
    r_search=0.05, max_pairs=None)
```

Per-primitive **unsigned** min distance to the collider, capped at `r_search`
(primitives with no candidate within `r_search` return exactly `r_search`):

- `dmin_v [N]` — vertex → closest collider face (PT)
- `dmin_eg [E_g] | None` — edge → closest collider edge (EE)
- `dmin_t [F_g] | None` — cloth face → closest collider *vertex* (reverse PT;
  builds a transient cloth-face BVH per call)

```python
sd, normal, face_id = collider.query_signed_distance(
    garment_pos, r_search=0.05, max_pairs=None)
```

Closest-collider-face signed **plane** distance per garment vertex
(`sd [N]`, positive outside for CCW-wound colliders), unit outward normal
`[N, 3]`, winning face id `[N]` int (`-1`, `sd=+inf`, `normal=0` when nothing
within `r_search`). Note: this is the distance to the winning face's *plane* —
near sharp features (closest feature is a vertex/edge) it underestimates the
true distance; intended for penetration recovery, not as an SDF.

### Misc

```python
collider.verts            # [V_c, 3] current positions (read-only view)
collider.faces            # [F_c, 3]
collider.collider_edges() # [E_c, 2] deduplicated edges
collider.export_obj(path) # dump current pose as OBJ
collider.kappa, collider.d_hat   # mutable floats
```

### Factories

```python
make_sphere_collider(radius, kappa, d_hat, subdivisions=4, device="cuda")
make_collider_from_obj(obj_path, kappa, d_hat, device="cuda")
```

Both require `trimesh` (imported lazily).

---

## SelfCollision

Two-sided cloth-vs-cloth IPC force. Topology (faces, derived unique edges) is
fixed at construction; both BVHs are rebuilt on every `compute_force` call.

```python
SelfCollision(cloth_faces, kappa, d_hat, device="cuda",
              max_pt_pairs=None, max_ee_pairs=None)

force = sc.compute_force(cloth_pos)      # [N, 3]; sums to ~0 over the cloth
sc.cloth_faces, sc.cloth_edges           # read-only topology
```

Adjacency filtering (vertex ∈ face for PT; shared vertex for EE) and
`(a,b)/(b,a)` dedup happen on the Python side between broadphase and the
force kernels. `max_*_pairs` default to `max(1024, 64 · count)`.

---

## BVH (low level)

```python
bvh = BVH(max_primitives)      # allocates all device buffers once
bvh.build(pos, faces)          # rebuild (per frame); faces.shape[0] <= max_primitives
```

- `pos [V, 3]` float, `faces [F, 3]` int — auto dtype conversion, must be CUDA.
- To build an **edge BVH**, pass degenerate faces `[a, b, b]`; leaf id ==
  edge id.

```python
pairs = bvh.query_candidate_pairs(query_pos, d_hat, max_pairs=None)
# [M, 2] int (query_vertex_id, face_id); face AABBs inflated by d_hat.

pairs = bvh.query_edge_edge_pairs(query_edge_pos, d_hat, max_pairs=None)
# query_edge_pos: [Q, 2, 3] endpoint positions.
# [M, 2] int (query_edge_id, leaf_id); leaf AABBs inflated by d_hat.
```

Both raise `RuntimeError` if more than `max_pairs` (default
`max(1024, 64 · num_queries)`) hits are produced — catch and retry with a
larger cap. A BVH built over `< 2` primitives returns empty pair sets.

```python
bvh.scene_aabb()       # [6] float32 CPU: (min_x, min_y, min_z, max_x, max_y, max_z)
bvh.max_stack_size     # tree depth measured on the last build
bvh.num_faces          # primitive count of the last build
bvh.max_primitives     # allocation cap
bvh.raw                # underlying pybind handle
```

**Footgun:** `query_edge_edge_pairs` on a BVH that was built over faces (not
`[a,b,b]` edges) happily returns pair ids that are *face* ids; nothing checks
which flavor the BVH holds. The high-level classes manage this for you.

---

## Low-level force kernels

All take broadphase `pairs` and return a force tensor; pairs whose exact
distance is ≥ `d_hat` contribute nothing (broadphase overshoot is harmless).
All tensors must be float32/int32, CUDA, contiguous.

```python
compute_ipc_force(garment_pos, collider_pos, collider_faces,
                  pairs, kappa, d_hat)                    # → [N, 3]
```
PT one-sided. `pairs [M, 2] = (garment_vertex, collider_face)`; force on the
garment vertex only.

```python
compute_ipc_ee_force(garment_pos, garment_edges,
                     collider_pos, collider_edges,
                     pairs, kappa, d_hat)                 # → [N, 3]
```
EE one-sided. `pairs [M, 2] = (garment_edge, collider_edge)`; force on the two
garment-edge endpoints only.

```python
compute_ipc_pt_force_self(cloth_pos, cloth_faces, pairs, kappa, d_hat)  # → [N, 3]
compute_ipc_ee_force_self(cloth_pos, cloth_edges, pairs, kappa, d_hat)  # → [N, 3]
```
Two-sided: scatter to all 4 stencil vertices. **Caller must pre-filter**
adjacency (PT: vertex ∈ face; EE: shared vertex) and dedup EE pairs to
`a < b` — `SelfCollision` does both.

---

## Low-level distance kernels (OGC)

All return unsigned distances initialized to the sentinel `r_init`; a
primitive with no pair keeps `r_init` exactly.

```python
compute_pt_dmin(garment_pos, collider_pos, collider_faces, pairs,
                num_garment_verts, r_init)                 # → [N]
compute_ee_dmin(garment_pos, garment_edges, collider_pos, collider_edges,
                pairs, num_garment_edges, r_init)          # → [E_g]
compute_pt_dmin_face_side(collider_pos, cloth_pos, cloth_faces, pairs,
                          num_cloth_faces, r_init)         # → [F_g]
compute_pt_dmin_self(cloth_pos, cloth_faces, pairs,
                     num_cloth_verts, num_cloth_faces, r_init)  # → ([N], [F])
compute_ee_dmin_self(cloth_pos, cloth_edges, pairs,
                     num_cloth_edges, r_init)              # → [E]
compute_pt_signed_distance(garment_pos, collider_pos, collider_faces,
                           pairs, num_garment_verts)       # → (sd [N], normal [N,3], face_id [N])
```

---

## OGC Python helpers (`cucollide.ogc`)

```python
edge_id_flat, vert_idx_flat = build_vertex_to_edge_indices(garment_edges, N)
face_id_flat, vert_idx_flat = build_vertex_to_face_indices(garment_faces, N)
dEmin = aggregate_edge_to_vertex_min(edge_values, vert_idx_flat, edge_id_flat,
                                     num_vertices, sentinel)

bound = compute_ogc_bound(dmin_v, dmin_eg, edge_vert_idx_flat, edge_id_flat,
                          gamma_p, r_search,
                          dmin_t=None, face_vert_idx_flat=None, face_id_flat=None)
# b[v] = gamma_p * min(dmin_v[v], min over incident edges, min over incident faces)

X_next = truncate_displacement(X_curr, X_next, bound, dyn_mask=None)
X_out  = project_out_of_collider(X, signed_dist, normal, gamma_offset, dyn_mask=None)
```

Typical per-step loop with a guarantee (γ_p < 0.5):

```python
dmin_v, dmin_eg, dmin_t = collider.query_dmin(X, edges, faces, r_search=r)
b = compute_ogc_bound(dmin_v, dmin_eg, ev, ei, gamma_p=0.4, r_search=r,
                      dmin_t=dmin_t, face_vert_idx_flat=fv, face_id_flat=fi)
X_next = truncate_displacement(X, X_next_predicted, b, dyn_mask)
sd, n, _ = collider.query_signed_distance(X_next, r_search=r)
X_next = project_out_of_collider(X_next, sd, n, gamma_offset, dyn_mask)
```

---

## Concurrency

- Kernels are launched on the **legacy default CUDA stream**, not torch's
  current stream. Under plain eager PyTorch (which also uses the default
  stream) this is fine; if you wrap calls in `torch.cuda.Stream()` /
  CUDA graphs, insert explicit synchronization around cucollide calls.
- A `BVH` (and therefore `MeshCollider` / `SelfCollision`) instance is **not
  thread-safe**: `build` and queries share device buffers. Use one instance
  per thread, or lock.
- Broadphase queries do one device-to-host copy of the pair count → an
  implicit sync point per query.

## Error handling

- Python-layer and pybind-layer argument errors raise `ValueError` /
  `RuntimeError` (`TORCH_CHECK`).
- Pair-buffer overflow raises `RuntimeError` with the produced count in the
  message.
- Genuine CUDA errors inside kernels (e.g. illegal memory access from
  out-of-range face indices) currently **abort the process** via the
  `CUDA_CHECK` macro — validate untrusted mesh indices before passing them in
  (see [mesh_format.md](mesh_format.md)).
