"""Low-level API: run the BVH broadphase yourself and feed pairs to the kernels.

Use this layer when you want custom filtering between broadphase and force
evaluation, or when you only need candidate pairs / distances, not forces.

    python examples/03_low_level_bvh.py
"""

import torch

from cucollide import BVH, compute_ipc_force, make_sphere_collider


def main():
    collider = make_sphere_collider(radius=0.3, kappa=1.0, d_hat=0.01)
    verts, faces = collider.verts, collider.faces

    # 1. Build a BVH over the collider triangles. Allocate once with
    #    max_primitives, then rebuild (cheaply) whenever positions change.
    bvh = BVH(max_primitives=faces.shape[0])
    bvh.build(verts, faces)
    print(f"faces: {bvh.num_faces}, BVH depth (last build): {bvh.max_stack_size}")
    print(f"scene AABB: {bvh.scene_aabb().tolist()}")

    # 2. Broadphase: which (query_vertex, face) pairs are within d_hat
    #    (conservatively, by inflated-AABB overlap)?
    torch.manual_seed(0)
    n = 5000
    query = torch.randn(n, 3, device="cuda")
    query = 0.305 * query / query.norm(dim=-1, keepdim=True)  # shell just outside

    pairs = bvh.query_candidate_pairs(query, d_hat=0.01)
    print(f"candidate pairs: {pairs.shape[0]} for {n} query points")

    # 3. Narrowphase + force: exact point-triangle distance, IPC barrier
    #    gradient, atomically scattered to the query vertices.
    force = compute_ipc_force(query, verts, faces, pairs, kappa=1.0, d_hat=0.01)
    print(f"verts receiving force: {(force.norm(dim=-1) > 0).sum().item()}")

    # The pair buffer is preallocated; if it overflows, the call raises and
    # you retry with a bigger cap:
    try:
        bvh.query_candidate_pairs(torch.zeros(1, 3, device="cuda"), d_hat=100.0, max_pairs=8)
    except RuntimeError as e:
        print(f"expected overflow: {str(e).splitlines()[0][:80]}...")


if __name__ == "__main__":
    main()
