"""cucollide — GPU BVH broadphase + narrow-phase collision-detection queries for PyTorch.

A general triangle-mesh collision-detection toolkit: build a Linear BVH over a
mesh, then query points or another mesh against it for distances, penetration
(signed distance), and broadphase candidate pairs. Tensor in / tensor out, no
CPU↔GPU copies on the hot path. Detection only — no forces, no simulation.

Public API:
    BVH                    — Linear BVH (LBVH), rebuilt per frame over triangle
                             faces (or edges, via degenerate faces)
    MeshCollider           — High-level collider: BVH + distance / signed-distance
                             / broadphase queries in one object
    enumerate_unique_edges — [F, 3] faces → [E, 2] deduplicated edges
    compute_pt_dmin, ...   — low-level narrow-phase distance / signed-distance kernels

The CUDA backend is loaded from the prebuilt binary (``pip install .``) or
JIT-compiled on first import; see ``cucollide._ext`` for details.
"""

__version__ = "0.2.0"

from .bvh import BVH
from .collider import (
    MeshCollider,
    enumerate_unique_edges,
)
from ._ext import (
    compute_pt_dmin,
    compute_ee_dmin,
    compute_pt_dmin_face_side,
    compute_pt_signed_distance,
)

__all__ = [
    "BVH",
    "MeshCollider",
    "enumerate_unique_edges",
    "compute_pt_dmin",
    "compute_ee_dmin",
    "compute_pt_dmin_face_side",
    "compute_pt_signed_distance",
]
