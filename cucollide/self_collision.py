"""Cloth-vs-cloth self-collision via IPC barrier (PT + EE stencils).

Both stencil sides are on the same cloth, so the gradient is scattered to all
4 endpoints (vs. the one-sided scatter used for cloth-vs-collider in
:class:`MeshCollider`).

Topology (faces, derived edges) is fixed at construction; only positions vary
per call. Both BVHs (over faces and over edges) are rebuilt every call.

Filtering is done on the Python side after broadphase:
  PT: drop pairs where the query vertex equals one of the face's 3 vertices.
  EE: drop pairs where the two edges share any vertex; dedup ``(a, b)`` and
      ``(b, a)`` by keeping ``a < b`` only.
"""

from __future__ import annotations

import torch

from .bvh import BVH
from .collider import enumerate_unique_edges
from ._ext import (
    compute_ipc_pt_force_self as _compute_ipc_pt_force_self,
    compute_ipc_ee_force_self as _compute_ipc_ee_force_self,
)


class SelfCollision:
    """Cloth self-collision force handler.

    Args:
        cloth_faces: ``[F, 3]`` int — fixed-topology cloth triangles.
        kappa: IPC barrier stiffness.
        d_hat: IPC activation distance (squared distance < ``d_hat²`` activates).
        device: target device for internal buffers.
        max_pt_pairs: pre-allocated cap for PT broadphase output. Defaults to
            ``max(1024, 64 * N_verts)``.
        max_ee_pairs: pre-allocated cap for EE broadphase output. Defaults to
            ``max(1024, 64 * N_edges)``.
    """

    def __init__(
        self,
        cloth_faces: torch.Tensor,
        kappa: float,
        d_hat: float,
        device: str = "cuda",
        max_pt_pairs: int | None = None,
        max_ee_pairs: int | None = None,
    ):
        if cloth_faces.dim() != 2 or cloth_faces.shape[1] != 3:
            raise ValueError(f"cloth_faces must be [F, 3], got {tuple(cloth_faces.shape)}")
        if cloth_faces.shape[0] < 2:
            raise ValueError("cloth_faces must have at least 2 faces (BVH requirement)")

        self._device = torch.device(device)
        self._cloth_faces = cloth_faces.to(self._device).to(torch.int32).contiguous()
        self._cloth_edges = enumerate_unique_edges(self._cloth_faces).to(torch.int32).contiguous()

        # Highest vertex index referenced by the topology; validated against the
        # actual vertex count on every compute_force (O(1), no device sync).
        if int(self._cloth_faces.min()) < 0:
            raise ValueError("cloth_faces contains negative vertex indices")
        self._max_vert_idx = int(self._cloth_faces.max())

        self.kappa = float(kappa)
        self.d_hat = float(d_hat)

        # Edge BVH uses fake-triangle indices [a, b, b] so the existing face
        # BVH builder produces edge AABBs at every leaf.
        self._edge_fake_faces = torch.stack(
            [self._cloth_edges[:, 0], self._cloth_edges[:, 1], self._cloth_edges[:, 1]],
            dim=1,
        ).contiguous().to(torch.int32)

        F = int(self._cloth_faces.shape[0])
        E = int(self._cloth_edges.shape[0])
        self._face_bvh = BVH(max_primitives=F)
        self._edge_bvh = BVH(max_primitives=E) if E >= 2 else None

        self._max_pt_pairs = max_pt_pairs
        self._max_ee_pairs = max_ee_pairs

    # ------------------------------------------------------------- properties

    @property
    def cloth_faces(self) -> torch.Tensor:
        return self._cloth_faces

    @property
    def cloth_edges(self) -> torch.Tensor:
        return self._cloth_edges

    # ------------------------------------------------------------- main entry

    def compute_force(self, cloth_pos: torch.Tensor) -> torch.Tensor:
        """Returns IPC self-collision force ``[N, 3]`` (float32 cuda)."""
        cp = cloth_pos.to(self._device).to(torch.float32).contiguous()
        N = int(cp.shape[0])
        if self._max_vert_idx >= N:
            raise ValueError(
                f"cloth_faces reference vertex index {self._max_vert_idx}, but "
                f"cloth_pos has only {N} vertices."
            )

        max_pt = self._max_pt_pairs if self._max_pt_pairs is not None else max(1024, 64 * N)
        max_ee = self._max_ee_pairs if self._max_ee_pairs is not None else max(1024, 64 * int(self._cloth_edges.shape[0]))

        # ── PT: rebuild face BVH and query each cloth vertex ──
        self._face_bvh.build(cp, self._cloth_faces)
        pt_pairs = self._face_bvh.query_candidate_pairs(cp, d_hat=self.d_hat, max_pairs=max_pt)
        pt_pairs = self._filter_pt_adjacency(pt_pairs)
        f_pt = _compute_ipc_pt_force_self(
            cp, self._cloth_faces, pt_pairs, float(self.kappa), float(self.d_hat),
        )

        # ── EE: rebuild edge BVH and query each cloth edge ──
        if self._edge_bvh is not None:
            self._edge_bvh.build(cp, self._edge_fake_faces)
            edge_pos = cp[self._cloth_edges.long()].contiguous()  # [E, 2, 3]
            ee_pairs = self._edge_bvh.query_edge_edge_pairs(edge_pos, d_hat=self.d_hat, max_pairs=max_ee)
            ee_pairs = self._filter_ee_adjacency_and_dedup(ee_pairs)
            f_ee = _compute_ipc_ee_force_self(
                cp, self._cloth_edges, ee_pairs, float(self.kappa), float(self.d_hat),
            )
            return f_pt + f_ee
        return f_pt

    # ------------------------------------------------------------- filtering

    def _filter_pt_adjacency(self, pairs: torch.Tensor) -> torch.Tensor:
        """Drop pairs where the query vertex is one of the face's 3 vertices."""
        if pairs.shape[0] == 0:
            return pairs
        vids = pairs[:, 0].long()
        fids = pairs[:, 1].long()
        tri = self._cloth_faces[fids].long()  # [M, 3]
        adjacent = (vids.unsqueeze(1) == tri).any(dim=1)
        return pairs[~adjacent].contiguous()

    def _filter_ee_adjacency_and_dedup(self, pairs: torch.Tensor) -> torch.Tensor:
        """Drop pairs that share a vertex; keep only ``a < b`` to avoid double-counting."""
        if pairs.shape[0] == 0:
            return pairs
        eas = pairs[:, 0].long()
        ebs = pairs[:, 1].long()
        # Dedup
        keep_dedup = eas < ebs
        # Adjacency: any shared vertex among the 4 endpoints?
        ea_v = self._cloth_edges[eas].long()  # [M, 2]
        eb_v = self._cloth_edges[ebs].long()  # [M, 2]
        adjacent = (
            (ea_v[:, 0:1] == eb_v).any(dim=1)
            | (ea_v[:, 1:2] == eb_v).any(dim=1)
        )
        valid = keep_dedup & ~adjacent
        return pairs[valid].contiguous()
