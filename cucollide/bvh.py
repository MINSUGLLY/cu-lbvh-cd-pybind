"""Python convenience wrapper around the CUDA BVH."""

import torch

from ._ext import BVH as _BVH


class BVH:
    """LBVH built over triangle faces.

    Pattern:
        bvh = BVH(max_primitives=num_faces)
        bvh.build(pos, faces)         # call once per frame for dynamic colliders
        scene_aabb = bvh.scene_aabb() # [6] cpu float
    """

    def __init__(self, max_primitives: int):
        if max_primitives <= 0:
            raise ValueError(f"max_primitives must be > 0, got {max_primitives}")
        self._handle = _BVH()
        self._handle.init(int(max_primitives))
        self._max_primitives = int(max_primitives)

    def build(self, pos: torch.Tensor, faces: torch.Tensor) -> None:
        if pos.dtype != torch.float32:
            pos = pos.to(torch.float32)
        if faces.dtype != torch.int32:
            faces = faces.to(torch.int32)
        if not pos.is_cuda:
            raise ValueError("pos must be on CUDA")
        if not faces.is_cuda:
            raise ValueError("faces must be on CUDA")
        if faces.numel() > 0:
            lo = int(faces.min())
            hi = int(faces.max())
            if lo < 0 or hi >= pos.shape[0]:
                raise ValueError(
                    f"faces indices out of range: min={lo}, max={hi}, but pos has "
                    f"only {pos.shape[0]} vertices. Out-of-range indices cause an "
                    f"illegal memory access in the CUDA kernel."
                )
        self._handle.build(pos.contiguous(), faces.contiguous())

    def scene_aabb(self) -> torch.Tensor:
        """Returns [6] CPU float32 tensor: (min_x, min_y, min_z, max_x, max_y, max_z)."""
        return self._handle.scene_aabb()

    def query_candidate_pairs(
        self,
        query_pos: torch.Tensor,
        d_hat: float,
        max_pairs: int = None,
    ) -> torch.Tensor:
        """Per-vertex broadphase against the built BVH.

        Args:
            query_pos: [N, 3] float32 cuda — vertex positions to query.
            d_hat: activation distance; a face AABB is inflated by this amount
                for the overlap test.
            max_pairs: pre-allocated output capacity. Defaults to ``max(1024, 64*N)``.

        Returns:
            [M, 2] int32 cuda tensor of ``(vertex_idx, face_idx)`` candidate pairs.
            M may be 0 if no overlaps. Raises if the kernel emits more than ``max_pairs``.
        """
        if query_pos.dtype != torch.float32:
            query_pos = query_pos.to(torch.float32)
        if not query_pos.is_cuda:
            raise ValueError("query_pos must be on CUDA")
        N = query_pos.shape[0]
        if max_pairs is None:
            max_pairs = max(1024, 64 * N)
        return self._handle.query_candidate_pairs(
            query_pos.contiguous(), float(d_hat), int(max_pairs)
        )

    def query_edge_edge_pairs(
        self,
        query_edge_pos: torch.Tensor,
        d_hat: float,
        max_pairs: int = None,
    ) -> torch.Tensor:
        """Per-edge broadphase against the built BVH (which must be over edges).

        Args:
            query_edge_pos: [N, 2, 3] float32 cuda — endpoint positions for each
                of the N query edges.
            d_hat: activation distance; the BVH leaf AABBs are inflated by this
                amount before the AABB-vs-AABB overlap test.
            max_pairs: pre-allocated output capacity. Defaults to ``max(1024, 64*N)``.

        Returns:
            [M, 2] int32 cuda tensor of ``(query_edge_idx, bvh_leaf_idx)`` pairs.
        """
        if query_edge_pos.dtype != torch.float32:
            query_edge_pos = query_edge_pos.to(torch.float32)
        if not query_edge_pos.is_cuda:
            raise ValueError("query_edge_pos must be on CUDA")
        N = query_edge_pos.shape[0]
        if max_pairs is None:
            max_pairs = max(1024, 64 * N)
        return self._handle.query_edge_edge_pairs(
            query_edge_pos.contiguous(), float(d_hat), int(max_pairs)
        )

    @property
    def max_stack_size(self) -> int:
        return self._handle.max_stack_size()

    @property
    def num_faces(self) -> int:
        return self._handle.num_faces()

    @property
    def max_primitives(self) -> int:
        return self._max_primitives

    @property
    def raw(self):
        """Underlying pybind handle (for kernels that need direct device pointers)."""
        return self._handle
