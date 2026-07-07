"""Cloth-vs-cloth self collision: two layers pressed together.

SelfCollision applies the same IPC barrier as MeshCollider, but two-sided:
force is scattered to all four stencil vertices (Newton's third law), and
topologically adjacent primitives are filtered out so a triangle never
"collides" with its own vertices.

    python examples/02_self_collision.py
"""

import torch

from cucollide import SelfCollision


def two_layers(n: int = 16, gap: float = 0.004):
    """Two parallel n x n cloth layers separated by ``gap`` along z."""
    xs = torch.linspace(0, 1, n)
    grid = torch.stack(torch.meshgrid(xs, xs, indexing="ij"), dim=-1).reshape(-1, 2)

    layer_a = torch.cat([grid, torch.zeros(n * n, 1)], dim=1)
    layer_b = torch.cat([grid, torch.full((n * n, 1), gap)], dim=1)
    pos = torch.cat([layer_a, layer_b], dim=0)

    idx = torch.arange(n * n).reshape(n, n)
    a, b = idx[:-1, :-1].reshape(-1), idx[:-1, 1:].reshape(-1)
    c, d = idx[1:, :-1].reshape(-1), idx[1:, 1:].reshape(-1)
    tris = torch.cat(
        [torch.stack([a, b, c], dim=1), torch.stack([b, d, c], dim=1)], dim=0
    )
    faces = torch.cat([tris, tris + n * n], dim=0).to(torch.int32)  # both layers
    return pos.cuda(), faces.cuda()


def main():
    pos, faces = two_layers(n=16, gap=0.004)

    # Topology is fixed at construction; only positions change per call.
    sc = SelfCollision(faces, kappa=1.0, d_hat=0.01)

    force = sc.compute_force(pos)

    n_half = pos.shape[0] // 2
    fz_a = force[:n_half, 2].mean().item()
    fz_b = force[n_half:, 2].mean().item()
    print(f"mean z-force layer A (z=0)    : {fz_a:+.4e}   (pushed down)")
    print(f"mean z-force layer B (z=0.004): {fz_b:+.4e}   (pushed up)")
    print(f"total force (Newton's 3rd law): {force.sum(dim=0).norm().item():.3e}  (~0)")


if __name__ == "__main__":
    main()
