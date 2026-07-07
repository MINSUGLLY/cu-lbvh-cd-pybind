"""Low-level API: drive the BVH broadphase yourself, then a narrow-phase kernel.

Use this layer when you want to run the broadphase, inspect or filter the raw
candidate pairs, and call a narrow-phase distance kernel directly — instead of
letting :class:`MeshCollider` orchestrate it for you.

The pipeline here is:

  1. ``BVH(max_primitives)`` + ``build(pos, faces)`` — build an LBVH over triangles
  2. ``scene_aabb()``                               — inspect the world bounds
  3. ``query_candidate_pairs(points, radius)``      — broadphase (point, face) pairs
  4. ``compute_pt_dmin(...)``                        — exact point-triangle distances

Detection only — no forces. Run on a machine with a CUDA GPU:

    python examples/03_low_level_bvh.py
"""

import torch

from cucollide import BVH, compute_pt_dmin


def icosphere(radius: float, subdivisions: int = 4):
    """Icosphere as (verts [V, 3] float32, faces [F, 3] int32) tensors on CUDA."""
    import trimesh

    m = trimesh.creation.icosphere(subdivisions=int(subdivisions), radius=float(radius))
    return (torch.tensor(m.vertices, dtype=torch.float32, device="cuda"),
            torch.tensor(m.faces, dtype=torch.int32, device="cuda"))


def main():
    if not torch.cuda.is_available():
        print("This example needs a CUDA GPU. No CUDA device found — skipping.")
        return

    # Just a source of triangles; below we work with the raw (verts, faces)
    # tensors and the low-level BVH directly.
    radius = 0.3
    verts, faces = icosphere(radius)  # [V, 3] f32 cuda, [F, 3] i32 cuda

    # 1. Build a BVH over the triangles. Allocate once with max_primitives, then
    #    rebuild (cheaply) whenever the positions change.
    bvh = BVH(max_primitives=faces.shape[0])
    bvh.build(verts, faces)
    print(f"faces: {bvh.num_faces}, BVH depth (last build): {bvh.max_stack_size}")

    aabb = bvh.scene_aabb().tolist()  # [6] cpu: (min_xyz, max_xyz)
    print(f"scene AABB min: ({aabb[0]:+.3f}, {aabb[1]:+.3f}, {aabb[2]:+.3f})")
    print(f"scene AABB max: ({aabb[3]:+.3f}, {aabb[4]:+.3f}, {aabb[5]:+.3f})")

    # 2. A shell of query points sitting just outside the sphere surface.
    torch.manual_seed(0)
    n = 5000
    query = torch.randn(n, 3, device="cuda")
    query = 0.32 * query / query.norm(dim=-1, keepdim=True)  # radius 0.32 shell

    # 3. Broadphase: which (query_point_idx, face_idx) pairs are within `radius`
    #    (conservatively, by inflated-AABB overlap)? `radius` is the search margin.
    radius = 0.05
    # The pair buffer is preallocated. Each shell point overlaps a local patch of
    # faces — a bit more than the default 64*N cap allows here — so size it
    # explicitly. Overflow raises rather than silently truncating (see below).
    pairs = bvh.query_candidate_pairs(query, radius=radius, max_pairs=64 * n * 4)
    print(f"\ncandidate pairs: {pairs.shape[0]} for {n} query points "
          f"(radius={radius})")
    if pairs.shape[0] > 0:
        p0 = pairs[0].tolist()
        print(f"first pair: point_idx={p0[0]}, face_idx={p0[1]}")

    # 4. Narrow-phase: exact point-triangle distance. atomicMin over all candidate
    #    pairs; query points with no pair keep the sentinel `r_init`.
    r_init = radius
    dmin = compute_pt_dmin(query, verts, faces, pairs, n, r_init)

    hit = dmin < r_init  # points that found a face within the search radius
    print(f"\nquery points with a face in range: {int(hit.sum())} / {n}")
    if int(hit.sum()) > 0:
        d = dmin[hit]
        print(f"point-triangle distance  min={d.min():.4f}  "
              f"mean={d.mean():.4f}  max={d.max():.4f}")
        # The shell is ~0.02 outside a radius-0.3 surface; distances land near
        # that (the icosphere mesh is a faceted approximation of the sphere).
        print(f"(shell is ~{0.32 - 0.3:.2f} outside the radius-{0.3} surface)")

    # The pair buffer is preallocated; if the broadphase overflows it, the call
    # raises and you retry with a larger cap.
    try:
        bvh.query_candidate_pairs(
            torch.zeros(1, 3, device="cuda"), radius=100.0, max_pairs=8)
    except RuntimeError as e:
        print(f"\nexpected overflow: {str(e).splitlines()[0][:80]}...")


if __name__ == "__main__":
    main()
