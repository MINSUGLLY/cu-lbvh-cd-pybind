"""Query points vs. a sphere collider: distances, signed distances, normals.

Builds a sphere collider (an icosphere mesh routed through the BVH pipeline),
makes a small grid of query points spanning the sphere, and demonstrates the two
core detection queries:

  * ``query_distance``        — unsigned point→surface distance (point-triangle)
  * ``query_signed_distance`` — signed distance (neg = inside, pos = outside) plus
                                the unit outward normal and the winning face id

Detection only — no forces, no simulation. Run on a machine with a CUDA GPU:

    python examples/01_sphere_collider.py
"""

import torch

from cucollide import MeshCollider


def icosphere(radius: float, subdivisions: int = 3):
    """Build an icosphere as (verts [V, 3] float32, faces [F, 3] int32) tensors.

    Mesh generation lives in the caller, not the library — cucollide takes plain
    triangle tensors. Any mesh source (trimesh, open3d, your own loader) works.
    """
    import trimesh

    m = trimesh.creation.icosphere(subdivisions=int(subdivisions), radius=float(radius))
    return (torch.tensor(m.vertices, dtype=torch.float32),
            torch.tensor(m.faces, dtype=torch.int32))


def make_query_grid(n: int = 5, extent: float = 0.5):
    """A small n x n x n grid of points centered on the origin (spans the sphere)."""
    ticks = torch.linspace(-extent, extent, n)
    gx, gy, gz = torch.meshgrid(ticks, ticks, ticks, indexing="ij")
    return torch.stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)], dim=1)


def main():
    if not torch.cuda.is_available():
        print("This example needs a CUDA GPU. No CUDA device found — skipping.")
        return

    radius = 0.3
    # Sphere of radius 0.3 at the origin, built as an icosphere mesh. All queries
    # go through the same BVH + narrow-phase path as any arbitrary triangle mesh.
    collider = MeshCollider(*icosphere(radius, subdivisions=3))
    print(f"sphere collider: radius={radius}, "
          f"{collider.verts.shape[0]} verts, {collider.faces.shape[0]} faces")

    # A grid of query points that straddles the surface: corners are outside the
    # sphere, points near the origin are deep inside.
    points = make_query_grid(n=3, extent=0.5).cuda()
    print(f"query points: {points.shape[0]}")

    # r_search caps how far we look for a nearby face. Points farther than this
    # from the surface get a sentinel (see the query docs); pick it generously so
    # every grid point finds the surface here.
    r_search = 1.0
    # Broadphase pre-allocates a candidate-pair buffer. Every point inside the
    # search radius of a closed surface sees many faces, so for a dense mesh +
    # generous radius we size the buffer explicitly (defaults suit local queries).
    max_pairs = 1 << 16

    # --- unsigned distance to the surface -------------------------------------
    dist = collider.query_distance(points, r_search=r_search, max_pairs=max_pairs)

    # --- signed distance + outward normal (SDF-like) --------------------------
    sd, normal, face_id = collider.query_signed_distance(
        points, r_search=r_search, max_pairs=max_pairs)

    inside = sd < 0
    print(f"points inside the sphere : {int(inside.sum())}")
    print(f"points outside the sphere: {int((~inside).sum())}")

    # For a sphere the exact signed distance is ||p|| - radius; compare a few.
    analytic = points.norm(dim=1) - radius
    max_err = (sd - analytic).abs().max().item()
    print(f"max |signed_dist - (||p|| - radius)| over grid: {max_err:.4e}")

    # Print a handful: the origin (deep inside), an axis point straddling the
    # surface, and a far corner (well outside).
    show = [0, points.shape[0] // 2, points.shape[0] - 1]
    print("\n  idx        point            unsigned   signed   face   outward-normal")
    for i in show:
        p = points[i].tolist()
        n = normal[i].tolist()
        side = "inside " if sd[i] < 0 else "outside"
        print(f"  {i:3d}  ({p[0]:+.2f},{p[1]:+.2f},{p[2]:+.2f})   "
              f"{dist[i]:7.4f}  {sd[i]:+7.4f} {side} {int(face_id[i]):4d}  "
              f"({n[0]:+.2f},{n[1]:+.2f},{n[2]:+.2f})")

    # For an outward-oriented sphere the normal should point radially: at a point
    # away from the origin, normal ~ p / ||p||.
    far = show[-1]
    radial = points[far] / points[far].norm()
    cos = float(torch.dot(normal[far], radial))
    print(f"\n  normal at point {far} aligns with radial direction: cos = {cos:+.4f}")

    # Move the sphere far away; now every grid point is outside and distant.
    collider.translate(torch.tensor([10.0, 0.0, 0.0]))
    sd_after, _, face_after = collider.query_signed_distance(points, r_search=r_search)
    found = int((face_after >= 0).sum())
    print(f"\nafter moving sphere away (r_search={r_search}): "
          f"points with a face in range = {found} (expect 0)")


if __name__ == "__main__":
    main()
