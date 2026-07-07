"""Cloth vertices vs. a sphere collider: the 10-line quick start.

A cloth grid hovers just above a sphere; the collider returns the IPC barrier
penalty force on every cloth vertex. Run on a machine with a CUDA GPU:

    python examples/01_sphere_collider.py
"""

import torch

from cucollide import make_sphere_collider, enumerate_unique_edges


def make_cloth_grid(n: int = 32, size: float = 1.0, y: float = 0.31):
    """A flat n x n vertex grid in the y-plane, plus its triangle faces."""
    xs = torch.linspace(-size / 2, size / 2, n)
    zs = torch.linspace(-size / 2, size / 2, n)
    grid = torch.stack(torch.meshgrid(xs, zs, indexing="ij"), dim=-1)  # [n, n, 2]
    pos = torch.zeros(n, n, 3)
    pos[..., 0] = grid[..., 0]
    pos[..., 1] = y
    pos[..., 2] = grid[..., 1]
    pos = pos.reshape(-1, 3)

    idx = torch.arange(n * n).reshape(n, n)
    a, b = idx[:-1, :-1].reshape(-1), idx[:-1, 1:].reshape(-1)
    c, d = idx[1:, :-1].reshape(-1), idx[1:, 1:].reshape(-1)
    faces = torch.cat(
        [torch.stack([a, b, c], dim=1), torch.stack([b, d, c], dim=1)], dim=0
    ).to(torch.int32)
    return pos.cuda(), faces.cuda()


def main():
    # Sphere of radius 0.3 at the origin. kappa = barrier stiffness,
    # d_hat = activation distance (world units): force turns on when the
    # cloth-to-surface distance drops below d_hat.
    collider = make_sphere_collider(radius=0.3, kappa=1.0, d_hat=0.02)

    cloth_pos, cloth_faces = make_cloth_grid(n=32, y=0.31)  # 1 cm above the pole
    cloth_edges = enumerate_unique_edges(cloth_faces)

    # Point-triangle only:
    force_pt = collider.compute_force(cloth_pos)

    # Point-triangle + edge-edge:
    force = collider.compute_force(cloth_pos, garment_edges=cloth_edges)

    active = (force.norm(dim=-1) > 0).sum().item()
    print(f"cloth verts: {cloth_pos.shape[0]}, verts in contact zone: {active}")
    print(f"max |force| (PT only) : {force_pt.norm(dim=-1).max().item():.4e}")
    print(f"max |force| (PT + EE) : {force.norm(dim=-1).max().item():.4e}")

    # Move the sphere down; contact force disappears.
    collider.translate(torch.tensor([0.0, -1.0, 0.0]))
    force_after = collider.compute_force(cloth_pos)
    print(f"after moving sphere away: max |force| = {force_after.norm(dim=-1).max().item():.4e}")


if __name__ == "__main__":
    main()
