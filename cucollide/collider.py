"""High-level collider abstraction.

A ``MeshCollider`` owns a triangle mesh in rest pose, plus per-frame pose state,
plus a BVH built over the *current* face positions. It exposes ``compute_force``
which returns IPC-barrier per-vertex penalty force on garment vertices.

Sphere colliders are constructed via :func:`make_sphere_collider` which builds an
icosphere mesh — they go through the same BVH/IPC pipeline as arbitrary meshes
(no analytical fast path).
"""

from __future__ import annotations

import os
import torch

from .bvh import BVH
from ._ext import compute_ipc_force as _compute_ipc_force
from ._ext import compute_ipc_ee_force as _compute_ipc_ee_force
from ._ext import compute_pt_dmin as _compute_pt_dmin
from ._ext import compute_ee_dmin as _compute_ee_dmin
from ._ext import compute_pt_dmin_face_side as _compute_pt_dmin_face_side
from ._ext import compute_pt_signed_distance as _compute_pt_signed_distance


def _validate_indices(idx: torch.Tensor, num_verts: int, name: str) -> None:
    """Range-check an index tensor before it reaches the CUDA kernels.

    Out-of-range face/edge indices dereference out-of-bounds device memory in
    the kernels — an illegal memory access that poisons the whole CUDA context
    (the process must restart), or, worse, a silent out-of-bounds read that
    produces garbage forces. Catching it here (one cheap reduction) turns that
    into a clear Python ``ValueError``. Common triggers: 1-based OBJ indices,
    ``-1`` padding from quad triangulation, or a mismatched vertex buffer.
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
    """Triangle-mesh collider with BVH-accelerated IPC force.

    Pose is updated per frame via :meth:`set_pose`; either ``transform`` (rigid
    4x4) or ``verts`` (override current vertex positions) is accepted.
    """

    def __init__(
        self,
        rest_verts: torch.Tensor,
        faces: torch.Tensor,
        kappa: float,
        d_hat: float,
        device: str = "cuda",
    ):
        if rest_verts.dim() != 2 or rest_verts.shape[1] != 3:
            raise ValueError(f"rest_verts must be [V, 3], got {tuple(rest_verts.shape)}")
        if faces.dim() != 2 or faces.shape[1] != 3:
            raise ValueError(f"faces must be [F, 3], got {tuple(faces.shape)}")
        if faces.shape[0] < 2:
            raise ValueError("collider must have at least 2 faces (BVH requirement)")

        self._device = torch.device(device)
        self._rest_verts = rest_verts.to(self._device).to(torch.float32).contiguous()
        self._faces = faces.to(self._device).to(torch.int32).contiguous()
        _validate_indices(self._faces, self._rest_verts.shape[0], "faces")
        self._cur_verts = self._rest_verts.clone()

        self.kappa = float(kappa)
        self.d_hat = float(d_hat)

        # Face BVH (for point-triangle queries).
        self._bvh = BVH(max_primitives=int(self._faces.shape[0]))
        self._dirty = True
        self._edge_dirty = True

        # Edge BVH (for edge-edge queries). Each collider edge is encoded as a
        # degenerate "triangle" [a, b, b] so the existing face BVH builder
        # produces an edge AABB at every leaf; the leaf id == edge id.
        self._collider_edges = enumerate_unique_edges(self._faces)  # [E, 2] int32
        E = int(self._collider_edges.shape[0])
        if E >= 2:
            self._edge_fake_faces = torch.stack(
                [self._collider_edges[:, 0],
                 self._collider_edges[:, 1],
                 self._collider_edges[:, 1]],
                dim=1,
            ).contiguous().to(torch.int32)
            self._edge_bvh = BVH(max_primitives=E)
        else:
            self._edge_fake_faces = None
            self._edge_bvh = None

    # ------------------------------------------------------------------ pose

    def set_pose(
        self,
        transform: torch.Tensor | None = None,
        verts: torch.Tensor | None = None,
    ) -> None:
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

    # ------------------------------------------------------------------ force

    def _ensure_bvh(self) -> None:
        if self._dirty:
            self._bvh.build(self._cur_verts, self._faces)
            self._dirty = False

    def _ensure_edge_bvh(self) -> None:
        if self._edge_bvh is not None and self._edge_dirty:
            self._edge_bvh.build(self._cur_verts, self._edge_fake_faces)
            self._edge_dirty = False

    def compute_force(
        self,
        garment_pos: torch.Tensor,
        garment_edges: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns IPC penalty force ``[N, 3]`` (float32 cuda) on the garment.

        Always includes the point-triangle (PT) stencil. When ``garment_edges``
        is provided, also accumulates the edge-edge (EE) stencil. Force points
        away from the collider in the barrier zone (``d² < d_hat²``).

        Args:
            garment_pos: ``[N, 3]`` cloth vertex positions.
            garment_edges: optional ``[E_g, 2]`` int tensor — cloth edge indices.
                Skip to disable EE entirely.
        """
        self._ensure_bvh()
        gp = garment_pos.to(self._device).to(torch.float32).contiguous()

        # PT
        pt_pairs = self._bvh.query_candidate_pairs(gp, d_hat=self.d_hat)
        force = _compute_ipc_force(
            gp, self._cur_verts, self._faces, pt_pairs,
            float(self.kappa), float(self.d_hat),
        )

        # EE
        if garment_edges is not None and self._edge_bvh is not None:
            self._ensure_edge_bvh()
            ge = garment_edges.to(self._device).to(torch.int32).contiguous()
            _validate_indices(ge, gp.shape[0], "garment_edges")
            # Resolve garment edge endpoints to positions: [E_g, 2, 3]
            query_edge_pos = gp[ge.long()].contiguous()
            ee_pairs = self._edge_bvh.query_edge_edge_pairs(query_edge_pos, d_hat=self.d_hat)
            force_ee = _compute_ipc_ee_force(
                gp, ge, self._cur_verts, self._collider_edges.to(torch.int32),
                ee_pairs, float(self.kappa), float(self.d_hat),
            )
            force = force + force_ee

        return force

    def collider_edges(self) -> torch.Tensor:
        """Read-only view of the deduplicated collider edges ``[E, 2]`` (int32 cuda)."""
        return self._collider_edges

    # ──────────────────────────────────────────────────────── OGC trust region
    def query_dmin(
        self,
        garment_pos: torch.Tensor,
        garment_edges: torch.Tensor | None = None,
        garment_faces: torch.Tensor | None = None,
        r_search: float = 0.05,
        max_pairs: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Per-cloth-primitive minimum distance to the collider, capped at ``r_search``.

        Returns ``(dmin_v, dmin_eg, dmin_t)`` where:
          * ``dmin_v`` ``[N_g]``  — closest distance from each cloth vertex to any
            collider face (PT). Vertices with no candidate within ``r_search`` get
            ``r_search`` as a sentinel.
          * ``dmin_eg`` ``[E_g]`` — closest distance from each cloth edge to any
            collider edge (EE). ``None`` if ``garment_edges`` is not provided.
          * ``dmin_t`` ``[F_g]``  — closest distance from each cloth face to any
            collider VERTEX (PT, swapped). ``None`` if ``garment_faces`` is not
            provided. Critical for catching cases where a cloth face slides over
            a sharp collider vertex without any cloth vertex coming close.

        All three are unsigned. The full OGC bound at cloth vertex ``v`` is
        ``b[v] = gamma_p * min(dmin_v[v], dEmin[v], dTmin[v])`` where ``dEmin`` is
        aggregated over edges incident to v and ``dTmin`` over faces incident to v.
        """
        self._ensure_bvh()
        gp = garment_pos.to(self._device).to(torch.float32).contiguous()
        N_g = int(gp.shape[0])

        # OGC's r_search is typically 5-50× the IPC d_hat, so pair counts grow
        # accordingly. Allow caller override; otherwise size aggressively.
        pt_max = max_pairs if max_pairs is not None else max(16384, 512 * N_g)

        # PT (cloth_v vs collider_f)
        pt_pairs = self._bvh.query_candidate_pairs(gp, d_hat=r_search,
                                                   max_pairs=pt_max)
        dmin_v = _compute_pt_dmin(
            gp, self._cur_verts, self._faces, pt_pairs,
            num_garment_verts=N_g, r_init=float(r_search),
        )

        # EE (cloth_e vs collider_e) — optional
        dmin_eg = None
        if garment_edges is not None and self._edge_bvh is not None:
            self._ensure_edge_bvh()
            ge = garment_edges.to(self._device).to(torch.int32).contiguous()
            _validate_indices(ge, N_g, "garment_edges")
            E_g = int(ge.shape[0])
            ee_max = max_pairs if max_pairs is not None else max(16384, 512 * E_g)
            query_edge_pos = gp[ge.long()].contiguous()
            ee_pairs = self._edge_bvh.query_edge_edge_pairs(
                query_edge_pos, d_hat=r_search, max_pairs=ee_max)
            dmin_eg = _compute_ee_dmin(
                gp, ge, self._cur_verts, self._collider_edges.to(torch.int32),
                ee_pairs, num_garment_edges=E_g, r_init=float(r_search),
            )

        # PT face-side (collider_v vs cloth_f) — optional, requires cloth-face BVH
        dmin_t = None
        if garment_faces is not None:
            gf = garment_faces.to(self._device).to(torch.int32).contiguous()
            _validate_indices(gf, N_g, "garment_faces")
            F_g = int(gf.shape[0])
            # Build / rebuild a transient cloth-face BVH (rebuilt each call since
            # cloth deforms every frame).
            if (not hasattr(self, "_cloth_face_bvh")
                    or self._cloth_face_bvh is None
                    or self._cloth_face_bvh.max_primitives < F_g):
                self._cloth_face_bvh = BVH(max_primitives=F_g)
            self._cloth_face_bvh.build(gp, gf)
            n_collider_v = int(self._cur_verts.shape[0])
            face_max = max_pairs if max_pairs is not None else max(16384, 512 * n_collider_v)
            face_pairs = self._cloth_face_bvh.query_candidate_pairs(
                self._cur_verts, d_hat=r_search, max_pairs=face_max)
            dmin_t = _compute_pt_dmin_face_side(
                self._cur_verts, gp, gf, face_pairs,
                num_cloth_faces=F_g, r_init=float(r_search),
            )

        return dmin_v, dmin_eg, dmin_t

    # ─────────────────────────────── Closest-point + signed distance (Mode B+)
    def query_signed_distance(
        self,
        garment_pos: torch.Tensor,
        r_search: float = 0.05,
        max_pairs: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-cloth-vertex closest-face PT signed distance + outward normal.

        For each cloth vertex within ``r_search`` of any collider face, returns
        the signed distance to the closest face's plane (positive when on the
        outward side of the CCW-oriented face) and the unit outward normal.
        Vertices with no candidate within ``r_search`` get ``(+inf, (0,0,0))``.

        Used by the OGC penetration-recovery step: any cloth vertex with
        ``signed_dist < gamma_offset`` is pushed outward to ``closest_pt +
        gamma_offset * normal`` so that hard non-penetration is restored when
        a kinematic collider has overrun the cloth.

        Returns:
            signed_dist: ``[N_g]`` float32 cuda.
            normal:      ``[N_g, 3]`` float32 cuda — unit outward CCW normal.
            face_id:     ``[N_g]`` int32 cuda — winning face id, ``-1`` if none.
        """
        self._ensure_bvh()
        gp = garment_pos.to(self._device).to(torch.float32).contiguous()
        N_g = int(gp.shape[0])

        pt_max = max_pairs if max_pairs is not None else max(16384, 512 * N_g)
        pt_pairs = self._bvh.query_candidate_pairs(gp, d_hat=r_search,
                                                   max_pairs=pt_max)
        sd, n, fid = _compute_pt_signed_distance(
            gp, self._cur_verts, self._faces, pt_pairs,
            num_garment_verts=N_g)
        return sd, n, fid

    # ------------------------------------------------------------------ I/O

    @property
    def verts(self) -> torch.Tensor:
        return self._cur_verts

    @property
    def faces(self) -> torch.Tensor:
        return self._faces

    def export_obj(self, path: str) -> None:
        """Dump current pose to a Wavefront OBJ file."""
        v = self._cur_verts.detach().cpu().numpy()
        f = self._faces.detach().cpu().numpy()
        with open(path, "w") as fh:
            for vv in v:
                fh.write(f"v {vv[0]:.6f} {vv[1]:.6f} {vv[2]:.6f}\n")
            for face in f:
                fh.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")


# ---------------------------------------------------------------------- factories


def make_sphere_collider(
    radius: float,
    kappa: float,
    d_hat: float,
    subdivisions: int = 4,
    device: str = "cuda",
) -> MeshCollider:
    """Build a sphere collider as an icosphere mesh routed through the BVH+IPC path."""
    import trimesh

    sphere = trimesh.creation.icosphere(subdivisions=int(subdivisions), radius=float(radius))
    v = torch.tensor(sphere.vertices, dtype=torch.float32)
    f = torch.tensor(sphere.faces, dtype=torch.int32)
    return MeshCollider(v, f, kappa=kappa, d_hat=d_hat, device=device)


def make_collider_from_obj(
    obj_path: str,
    kappa: float,
    d_hat: float,
    device: str = "cuda",
) -> MeshCollider:
    """Load a triangle-mesh collider from an OBJ file."""
    import trimesh

    mesh = trimesh.load(obj_path, process=False, force="mesh")
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(f"{obj_path} did not load as a Trimesh (got {type(mesh).__name__})")
    v = torch.tensor(mesh.vertices, dtype=torch.float32)
    f = torch.tensor(mesh.faces, dtype=torch.int32)
    return MeshCollider(v, f, kappa=kappa, d_hat=d_hat, device=device)
