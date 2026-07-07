"""cucollide — GPU BVH broadphase + IPC barrier collision forces for PyTorch.

Public API:
    BVH                    — Linear BVH (LBVH), rebuilt per frame over triangle
                             faces (or edges, via degenerate faces)
    MeshCollider           — High-level collider: BVH + IPC penalty force in one call
    SelfCollision          — Cloth-vs-cloth (two-sided) IPC force
    make_sphere_collider   — icosphere → MeshCollider (requires trimesh)
    make_collider_from_obj — OBJ file → MeshCollider (requires trimesh)
    enumerate_unique_edges — [F, 3] faces → [E, 2] deduplicated edges
    compute_ipc_force, ... — low-level force / distance kernels

The CUDA backend is loaded from the prebuilt binary (``pip install .``) or
JIT-compiled on first import; see ``cucollide._ext`` for details.
"""

__version__ = "0.1.0"

from .bvh import BVH
from .collider import (
    MeshCollider,
    make_sphere_collider,
    make_collider_from_obj,
    enumerate_unique_edges,
)
from .self_collision import SelfCollision
from .ogc import (
    build_vertex_to_edge_indices,
    build_vertex_to_face_indices,
    aggregate_edge_to_vertex_min,
    compute_ogc_bound,
    truncate_displacement,
    project_out_of_collider,
)
from ._ext import (
    compute_ipc_force,
    compute_ipc_ee_force,
    compute_ipc_pt_force_self,
    compute_ipc_ee_force_self,
    compute_pt_dmin,
    compute_ee_dmin,
    compute_pt_dmin_face_side,
    compute_pt_dmin_self,
    compute_ee_dmin_self,
    compute_pt_signed_distance,
)

__all__ = [
    "BVH",
    "MeshCollider",
    "SelfCollision",
    "make_sphere_collider",
    "make_collider_from_obj",
    "enumerate_unique_edges",
    "compute_ipc_force",
    "compute_ipc_ee_force",
    "compute_ipc_pt_force_self",
    "compute_ipc_ee_force_self",
    "compute_pt_dmin",
    "compute_ee_dmin",
    "compute_pt_dmin_face_side",
    "compute_pt_dmin_self",
    "compute_ee_dmin_self",
    "compute_pt_signed_distance",
    "build_vertex_to_edge_indices",
    "build_vertex_to_face_indices",
    "aggregate_edge_to_vertex_min",
    "compute_ogc_bound",
    "truncate_displacement",
    "project_out_of_collider",
]
