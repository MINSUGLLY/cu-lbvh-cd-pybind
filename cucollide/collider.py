"""High-level triangle-mesh collider for collision-detection queries.

A :class:`MeshCollider` owns a triangle mesh (rest pose + per-frame pose state)
and a BVH built over the *current* face positions. It answers narrow-phase
queries against that mesh:

  * :meth:`query_distance`        — unsigned point→mesh distance (point-triangle)
  * :meth:`query_signed_distance` — signed distance + outward normal (SDF-like)
  * :meth:`query_edge_distance`   — unsigned edge→mesh-edge distance (edge-edge)
  * :meth:`query_face_distance`   — unsigned distance from this mesh's vertices to
                                    another mesh's faces (face-side point-triangle)
  * :meth:`query_candidate_pairs` — raw broadphase (vertex, face) candidate pairs

Together the point-triangle, edge-edge, and face-side queries cover all contact
primitives needed for robust mesh-vs-mesh proximity. Detection only — the module
computes distances, not forces.

The collider takes a triangle mesh as plain tensors (``verts`` ``[V, 3]`` /
``faces`` ``[F, 3]``); loading meshes from files is the caller's concern.
"""

from __future__ import annotations

import torch

from .bvh import BVH
from ._ext import compute_pt_dmin as _compute_pt_dmin
from ._ext import compute_ee_dmin as _compute_ee_dmin
from ._ext import compute_pt_dmin_face_side as _compute_pt_dmin_face_side
from ._ext import compute_pt_signed_distance as _compute_pt_signed_distance


def _validate_indices(idx: torch.Tensor, num_verts: int, name: str) -> None:
    """Range-check an index tensor before it reaches the CUDA kernels.

    Out-of-range face/edge indices dereference out-of-bounds device memory in
    the kernels — an illegal memory access that poisons the whole CUDA context
    (the process must restart), or, worse, a silent out-of-bounds read that
    produces garbage. Catching it here (one cheap reduction) turns that into a
    clear Python ``ValueError``. Common triggers: 1-based OBJ indices, ``-1``
    padding from quad triangulation, or a mismatched vertex buffer.
    """
    if idx.numel() == 0:
        return
    lo = int(idx.min())
    hi = int(idx.max())
    if lo < 0 or hi >= num_verts:
        raise ValueError(
            f"{name} indices out of range: min={lo}, max={hi}, but there are "
            f"only {num_verts} vertices (valid range [0, {num_verts}))."
        )


def enumerate_unique_edges(faces: torch.Tensor) -> torch.Tensor:
    """Extract unique undirected edges from triangle indices.

    Args:
        faces: ``[F, 3]`` int tensor.

    Returns:
        ``[E, 2]`` int tensor with ``edges[i, 0] < edges[i, 1]`` and no duplicates.
    """
    if faces.dim() != 2 or faces.shape[1] != 3:
        raise ValueError(f"faces must be [F, 3], got {tuple(faces.shape)}")
    if faces.shape[0] == 0:
        return torch.empty((0, 2), dtype=faces.dtype, device=faces.device)
    e = torch.cat(
        [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], dim=0
    )
    e_sorted, _ = torch.sort(e, dim=1)
    return torch.unique(e_sorted, dim=0)


class MeshCollider:
    """Triangle-mesh collider with BVH-accelerated collision-detection queries.

    Args:
        verts: ``[V, 3]`` rest-pose vertex positions.
        faces: ``[F, 3]`` triangle indices (``F >= 2``, a BVH requirement).
        device: target CUDA device.

    Pose is updated per frame via :meth:`set_pose` (rigid ``transform`` or an
    explicit ``verts`` override) or :meth:`translate`. The BVH over faces (and,
    lazily, over edges) is rebuilt on first query after a pose change.
    """

    def __init__(
        self,
        verts: torch.Tensor,
        faces: torch.Tensor,
        device: str = "cuda",
    ):
        if verts.dim() != 2 or verts.shape[1] != 3:
            raise ValueError(f"verts must be [V, 3], got {tuple(verts.shape)}")
        if faces.dim() != 2 or faces.shape[1] != 3:
            raise ValueError(f"faces must be [F, 3], got {tuple(faces.shape)}")
        if faces.shape[0] < 2:
            raise ValueError("mesh must have at least 2 faces (BVH requirement)")

        self._device = torch.device(device)
        self._rest_verts = verts.to(self._device).to(torch.float32).contiguous()
        self._faces = faces.to(self._device).to(torch.int32).contiguous()
        _validate_indices(self._faces, self._rest_verts.shape[0], "faces")
        self._cur_verts = self._rest_verts.clone()

        # Face BVH (for point-triangle queries).
        self._bvh = BVH(max_primitives=int(self._faces.shape[0]))
        self._dirty = True
        self._edge_dirty = True

        # Edge BVH (for edge-edge queries). Each mesh edge is encoded as a
        # degenerate "triangle" [a, b, b] so the existing face BVH builder
        # produces an edge AABB at every leaf; the leaf id == edge id.
        self._mesh_edges = enumerate_unique_edges(self._faces)  # [E, 2] int32
        E = int(self._mesh_edges.shape[0])
        if E >= 2:
            self._edge_fake_faces = torch.stack(
                [self._mesh_edges[:, 0],
                 self._mesh_edges[:, 1],
                 self._mesh_edges[:, 1]],
                dim=1,
            ).contiguous().to(torch.int32)
            self._edge_bvh = BVH(max_primitives=E)
        else:
            self._edge_fake_faces = None
            self._edge_bvh = None

        # Transient BVH over a query mesh's faces, (re)built per face-side call.
        self._query_face_bvh: BVH | None = None

    # ------------------------------------------------------------------ pose

    def set_pose(
        self,
        transform: torch.Tensor | None = None,
        verts: torch.Tensor | None = None,
    ) -> None:
        """Update the current pose: either a rigid ``transform`` (4x4, absolute
        relative to rest) or an explicit ``verts`` override ``[V, 3]``."""
        if (transform is None) == (verts is None):
            raise ValueError("provide exactly one of transform or verts")
        if verts is not None:
            v = verts.to(self._device).to(torch.float32).contiguous()
            if v.shape != self._rest_verts.shape:
                raise ValueError(
                    f"verts shape {tuple(v.shape)} != rest {tuple(self._rest_verts.shape)}"
                )
            self._cur_verts = v
        else:
            T = transform.to(self._device).to(torch.float32)
            if T.shape != (4, 4):
                raise ValueError(f"transform must be [4, 4], got {tuple(T.shape)}")
            R = T[:3, :3]
            t = T[:3, 3]
            self._cur_verts = (self._rest_verts @ R.T + t).contiguous()
        self._dirty = True
        self._edge_dirty = True

    def translate(self, center: torch.Tensor) -> None:
        """Convenience for pure translation: cur_verts = rest_verts + center."""
        c = center.to(self._device).to(torch.float32).reshape(3)
        self._cur_verts = (self._rest_verts + c).contiguous()
        self._dirty = True
        self._edge_dirty = True

    # ------------------------------------------------------------------ bvh (lazy)

    def _ensure_bvh(self) -> None:
        if self._dirty:
            self._bvh.build(self._cur_verts, self._faces)
            self._dirty = False

    def _ensure_edge_bvh(self) -> None:
        if self._edge_bvh is not None and self._edge_dirty:
            self._edge_bvh.build(self._cur_verts, self._edge_fake_faces)
            self._edge_dirty = False

    # ------------------------------------------------------------------ broadphase

    def query_candidate_pairs(
        self,
        points: torch.Tensor,
        radius: float,
        max_pairs: int | None = None,
    ) -> torch.Tensor:
        """Raw broadphase: ``[M, 2]`` int32 ``(point_idx, face_idx)`` candidate
        pairs whose face AABB (inflated by ``radius``) overlaps the query point."""
        self._ensure_bvh()
        pts = points.to(self._device).to(torch.float32).contiguous()
        return self._bvh.query_candidate_pairs(pts, float(radius), max_pairs)

    # ------------------------------------------------------------------ distances

    def query_distance(
        self,
        points: torch.Tensor,
        r_search: float = 0.05,
        max_pairs: int | None = None,
    ) -> torch.Tensor:
        """Unsigned point→mesh distance.

        For each query point, returns the minimum point-triangle distance to any
        mesh face within ``r_search``. Points with no face within ``r_search``
        get ``r_search`` as a sentinel.

        Returns ``dmin`` ``[N]`` float32 cuda.
        """
        self._ensure_bvh()
        pts = points.to(self._device).to(torch.float32).contiguous()
        N = int(pts.shape[0])
        if N == 0:
            return torch.empty((0,), dtype=torch.float32, device=self._device)
        pt_max = max_pairs if max_pairs is not None else max(16384, 512 * N)
        pt_pairs = self._bvh.query_candidate_pairs(pts, float(r_search), pt_max)
        return _compute_pt_dmin(
            pts, self._cur_verts, self._faces, pt_pairs, N, float(r_search),
        )

    def query_edge_distance(
        self,
        edge_points: torch.Tensor,
        edges: torch.Tensor,
        r_search: float = 0.05,
        max_pairs: int | None = None,
    ) -> torch.Tensor:
        """Unsigned edge→mesh-edge distance.

        For each query edge, returns the minimum edge-edge distance to any of the
        mesh's edges within ``r_search`` (sentinel ``r_search`` if none).

        Args:
            edge_points: ``[P, 3]`` positions the ``edges`` index into.
            edges: ``[E, 2]`` int indices into ``edge_points``.

        Returns ``dmin`` ``[E]`` float32 cuda. Raises ``ValueError`` if the mesh
        has fewer than 2 edges (no edge BVH to query).
        """
        if self._edge_bvh is None:
            raise ValueError("mesh has fewer than 2 edges; edge-edge query unavailable")
        self._ensure_edge_bvh()
        ep = edge_points.to(self._device).to(torch.float32).contiguous()
        ed = edges.to(self._device).to(torch.int32).contiguous()
        _validate_indices(ed, ep.shape[0], "edges")
        E_q = int(ed.shape[0])
        if E_q == 0:
            return torch.empty((0,), dtype=torch.float32, device=self._device)
        ee_max = max_pairs if max_pairs is not None else max(16384, 512 * E_q)
        query_edge_pos = ep[ed.long()].contiguous()  # [E, 2, 3]
        ee_pairs = self._edge_bvh.query_edge_edge_pairs(query_edge_pos, float(r_search), ee_max)
        return _compute_ee_dmin(
            ep, ed, self._cur_verts, self._mesh_edges.to(torch.int32),
            ee_pairs, E_q, float(r_search),
        )

    def query_face_distance(
        self,
        query_verts: torch.Tensor,
        query_faces: torch.Tensor,
        r_search: float = 0.05,
        max_pairs: int | None = None,
    ) -> torch.Tensor:
        """Face-side unsigned distance: per query-mesh face, the minimum
        point-triangle distance from *this* mesh's vertices to that face.

        This complements :meth:`query_distance` (query points vs mesh faces): it
        catches the case where one of *this* mesh's sharp vertices slides over a
        query face without any query vertex coming close. A transient BVH over
        ``query_faces`` is rebuilt each call (the query mesh may deform).

        Returns ``dmin_t`` ``[F_q]`` float32 cuda (sentinel ``r_search`` if none).
        """
        self._ensure_bvh()
        qv = query_verts.to(self._device).to(torch.float32).contiguous()
        qf = query_faces.to(self._device).to(torch.int32).contiguous()
        _validate_indices(qf, qv.shape[0], "query_faces")
        F_q = int(qf.shape[0])
        if F_q == 0:
            return torch.empty((0,), dtype=torch.float32, device=self._device)
        if F_q < 2:
            raise ValueError("query_faces must have at least 2 faces (BVH requirement)")
        if self._query_face_bvh is None or self._query_face_bvh.max_primitives < F_q:
            self._query_face_bvh = BVH(max_primitives=F_q)
        self._query_face_bvh.build(qv, qf)
        n_mesh_v = int(self._cur_verts.shape[0])
        face_max = max_pairs if max_pairs is not None else max(16384, 512 * n_mesh_v)
        face_pairs = self._query_face_bvh.query_candidate_pairs(
            self._cur_verts, float(r_search), face_max)
        return _compute_pt_dmin_face_side(
            self._cur_verts, qv, qf, face_pairs, F_q, float(r_search),
        )

    def query_signed_distance(
        self,
        points: torch.Tensor,
        r_search: float = 0.05,
        max_pairs: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per query point, closest-face point-triangle signed distance + normal.

        For each query point within ``r_search`` of any mesh face, returns the
        signed distance to the closest face's plane (positive on the outward side
        of the CCW-oriented face, negative inside) and the unit outward normal.
        Points with no face within ``r_search`` get ``(+inf, (0,0,0), -1)``.

        Signed distance requires a consistently CCW-wound, outward-oriented mesh.

        Returns:
            signed_dist: ``[N]`` float32 cuda.
            normal:      ``[N, 3]`` float32 cuda — unit outward CCW normal.
            face_id:     ``[N]`` int32 cuda — winning face id, ``-1`` if none.
        """
        self._ensure_bvh()
        pts = points.to(self._device).to(torch.float32).contiguous()
        N = int(pts.shape[0])
        if N == 0:
            return (
                torch.empty((0,), dtype=torch.float32, device=self._device),
                torch.empty((0, 3), dtype=torch.float32, device=self._device),
                torch.empty((0,), dtype=torch.int32, device=self._device),
            )
        pt_max = max_pairs if max_pairs is not None else max(16384, 512 * N)
        pt_pairs = self._bvh.query_candidate_pairs(pts, float(r_search), pt_max)
        return _compute_pt_signed_distance(
            pts, self._cur_verts, self._faces, pt_pairs, N)

    # ------------------------------------------------------------------ I/O

    def mesh_edges(self) -> torch.Tensor:
        """Read-only view of the deduplicated mesh edges ``[E, 2]`` (int32 cuda)."""
        return self._mesh_edges

    @property
    def verts(self) -> torch.Tensor:
        return self._cur_verts

    @property
    def faces(self) -> torch.Tensor:
        return self._faces
