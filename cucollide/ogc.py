"""OGC trust-region truncation utilities.

Implements the per-vertex displacement bound from "Offset Geometric Contact"
(Chen et al., SIGGRAPH 2025) for cloth-vs-collider contact.

Geometric guarantee (inductive):

  Given that the current frame is feasible (no penetrations), if every vertex
  moves by no more than  ``b[v] = gamma_p * dmin_all[v]``  this step, with
  ``gamma_p < 0.5``, no two surfaces can have crossed each other. Hence the
  next frame is also feasible.

The per-vertex bound aggregates THREE sources of nearest-neighbor distance:

  * ``dmin_v[v]``         — vertex v's own PT distance to the closest collider
                            face (from `MeshCollider.query_dmin`).
  * ``dEmin[v]``          — min over cloth edges incident to v of EE distance
                            to the closest collider edge.
  * ``dTmin[v]``          — min over cloth faces incident to v of PT distance
                            from the collider's vertices to that cloth face.
                            (NOT computed in this version — see Caveats.)

  ``b[v] = gamma_p * min(dmin_v[v], dEmin[v], dTmin[v])``

Caveats (current scope):

  * These helpers cover cloth-vs-collider contact. For cloth self-collision,
    compute the per-primitive minima with ``compute_pt_dmin_self`` /
    ``compute_ee_dmin_self`` and aggregate them with the same
    :func:`aggregate_edge_to_vertex_min` / :func:`compute_ogc_bound` machinery.
"""

from __future__ import annotations

import torch


def build_vertex_to_edge_indices(
    garment_edges: torch.Tensor,
    num_vertices: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flat index pair for `scatter_min` from edge values onto vertex bins.

    Each edge contributes its scalar value to BOTH endpoint vertices.

    Returns:
        edge_idx_flat: ``[2 * E_g]`` int64 — for each (edge, endpoint), the
            edge id (use to index ``dmin_eg`` then aggregate to vertex).
        vert_idx_flat: ``[2 * E_g]`` int64 — for each (edge, endpoint), the
            target vertex id (the bin to scatter into).
    """
    if garment_edges.dim() != 2 or garment_edges.shape[1] != 2:
        raise ValueError(f"garment_edges must be [E, 2], got {tuple(garment_edges.shape)}")
    E = int(garment_edges.shape[0])
    edge_idx = torch.arange(E, dtype=torch.long, device=garment_edges.device)
    edge_idx_flat = edge_idx.repeat_interleave(2)
    vert_idx_flat = garment_edges.long().reshape(-1)
    _ = num_vertices  # not strictly needed; caller passes for symmetry
    return edge_idx_flat, vert_idx_flat


def build_vertex_to_face_indices(
    garment_faces: torch.Tensor,
    num_vertices: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flat index pair for ``scatter_min`` from face values onto vertex bins.

    Each face contributes its scalar value to ALL THREE vertex endpoints.

    Returns:
        face_idx_flat: ``[3 * F_g]`` int64 — for each (face, vertex slot), the
            face id (use to index ``dmin_t``, then aggregate to vertex).
        vert_idx_flat: ``[3 * F_g]`` int64 — target vertex id (scatter bin).
    """
    if garment_faces.dim() != 2 or garment_faces.shape[1] != 3:
        raise ValueError(f"garment_faces must be [F, 3], got {tuple(garment_faces.shape)}")
    F = int(garment_faces.shape[0])
    face_idx = torch.arange(F, dtype=torch.long, device=garment_faces.device)
    face_idx_flat = face_idx.repeat_interleave(3)
    vert_idx_flat = garment_faces.long().reshape(-1)
    _ = num_vertices
    return face_idx_flat, vert_idx_flat


def aggregate_edge_to_vertex_min(
    edge_values: torch.Tensor,
    vert_idx_flat: torch.Tensor,
    edge_idx_flat: torch.Tensor,
    num_vertices: int,
    sentinel: float,
) -> torch.Tensor:
    """``dEmin[v] = min(edge_values[e]) for e adj to v``. Returns ``[N]`` float.

    Vertices that are not endpoints of any edge get ``sentinel``.
    """
    out = torch.full((num_vertices,), sentinel,
                     dtype=edge_values.dtype, device=edge_values.device)
    contributed = edge_values[edge_idx_flat]                   # [2*E]
    # scatter_reduce_(amin) is in-place. Use scratch & include sentinel default.
    out.scatter_reduce_(0, vert_idx_flat, contributed, reduce="amin",
                        include_self=True)
    return out


def compute_ogc_bound(
    dmin_v: torch.Tensor,
    dmin_eg: torch.Tensor | None,
    edge_vert_idx_flat: torch.Tensor | None,
    edge_id_flat: torch.Tensor | None,
    gamma_p: float,
    r_search: float,
    dmin_t: torch.Tensor | None = None,
    face_vert_idx_flat: torch.Tensor | None = None,
    face_id_flat: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-vertex displacement bound ``b[v]`` from OGC trust region.

    ``b[v] = gamma_p * min(dmin_v[v], dEmin[v], dTmin[v])``. Components that
    are ``None`` are replaced by the sentinel ``r_search`` (i.e., contribute
    no constraint).

    Caller is responsible for clamping ``b`` to a non-negative minimum if the
    rollout may pass through slight penetration; here we only clip below by 0.
    """
    N = int(dmin_v.shape[0])
    sentinel = float(r_search)

    if dmin_eg is None:
        dEmin = torch.full((N,), sentinel, dtype=dmin_v.dtype, device=dmin_v.device)
    else:
        if edge_vert_idx_flat is None or edge_id_flat is None:
            raise ValueError("edge_vert_idx_flat / edge_id_flat required when dmin_eg is given")
        dEmin = aggregate_edge_to_vertex_min(
            dmin_eg, edge_vert_idx_flat, edge_id_flat,
            num_vertices=N, sentinel=sentinel)

    if dmin_t is None:
        dTmin = torch.full((N,), sentinel, dtype=dmin_v.dtype, device=dmin_v.device)
    else:
        if face_vert_idx_flat is None or face_id_flat is None:
            raise ValueError("face_vert_idx_flat / face_id_flat required when dmin_t is given")
        # Reuse the same aggregator (it's just scatter-min by vertex bin).
        dTmin = aggregate_edge_to_vertex_min(
            dmin_t, face_vert_idx_flat, face_id_flat,
            num_vertices=N, sentinel=sentinel)

    dmin_all = torch.minimum(torch.minimum(dmin_v, dEmin), dTmin).clamp_min_(0.0)
    return float(gamma_p) * dmin_all


def project_out_of_collider(
    X: torch.Tensor,
    signed_dist: torch.Tensor,
    normal: torch.Tensor,
    gamma_offset: float,
    dyn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Active penetration recovery: push cloth verts outside the collider.

    For each vertex with ``signed_dist < gamma_offset`` (i.e., inside the offset
    shell of the collider), translate by ``(gamma_offset - signed_dist) * normal``
    so the vertex ends up at ``closest_pt + gamma_offset * normal`` — sitting on
    the gamma-offset shell outside the collider surface.

    Vertices with no collider candidate (``signed_dist == +inf``) are unchanged.
    Pinned vertices are unchanged when ``dyn_mask`` is provided.

    Used after OGC trust-region truncate to handle the failure mode where a
    kinematic collider has overrun the cloth (cloth ended up inside).
    """
    push_mag = (float(gamma_offset) - signed_dist).clamp(min=0.0)             # [N]
    push = push_mag.unsqueeze(-1) * normal                                    # [N, 3]
    X_proj = X + push
    if dyn_mask is not None:
        m = dyn_mask.to(X.dtype).unsqueeze(-1)
        X_proj = m * X_proj + (1.0 - m) * X
    return X_proj


def truncate_displacement(
    X_curr: torch.Tensor,
    X_next: torch.Tensor,
    bound: torch.Tensor,
    dyn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Rescale per-vertex displacement so that ``|X_next - X_curr| <= bound``.

    Pure isotropic shrinkage; direction comes from the network. Pinned (kinematic)
    vertices skip the bound when ``dyn_mask`` is provided (truncation only on
    dynamic nodes; pin trajectory must already be feasible).

    Returns the corrected ``X_next``. ``bound`` is per-vertex ``[N]`` float; if
    ``bound[v] == 0`` the vertex is frozen at ``X_curr[v]``.
    """
    d = X_next - X_curr                                              # [N, 3]
    L = d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = (bound.unsqueeze(-1) / L).clamp(max=1.0)                 # [N, 1]
    X_truncated = X_curr + d * scale
    if dyn_mask is not None:
        # Only truncate on dynamic vertices; preserve pin trajectory.
        mask = dyn_mask.to(X_curr.dtype).unsqueeze(-1)
        X_truncated = mask * X_truncated + (1.0 - mask) * X_next
    return X_truncated
