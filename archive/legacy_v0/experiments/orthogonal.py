"""Design helpers. The caller assigns factors and supplies the payoff model."""
import torch
from core.efg_compiler import pack_batch
from solvers.batched_cfr import prepare


def l16():
    """15 nonzero binary contrasts of four independent columns, coded 0/1."""
    return torch.tensor([[bin(row & col).count("1") % 2 for col in range(1, 16)]
                         for row in range(16)], dtype=torch.int64)


def phase_grid(tree, xs, ys, configure, chance, legal, utility, device=None):
    """Reuse one tree across the Cartesian product, y varying fastest."""
    axes = [torch.as_tensor(axis, dtype=torch.float64, device="cpu") for axis in (xs, ys)]
    grid = torch.cartesian_prod(*axes)
    batch = pack_batch(tree, (configure(x, y) for x, y in grid.tolist()), chance, legal, utility)
    return grid, prepare(tree, batch, device)


def dirichlet_ensemble(matrix, concentration, count, seed=0):
    """Seeded CPU draws with structural zeros preserved. Restore global RNG."""
    center = torch.as_tensor(matrix, dtype=torch.float64, device="cpu")
    if (center.ndim != 2 or center.shape[0] != center.shape[1] or not len(center)
            or not (center >= 0).all() or not torch.allclose(center.sum(1), torch.ones_like(center[:, 0]),
                                                            rtol=0, atol=1e-7)
            or not 0 < concentration < float("inf") or count < 1):
        raise ValueError("Expected a stochastic matrix, positive concentration and count")
    samples = center.new_zeros((count, *center.shape))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        for i, row in enumerate(center):
            active = row > 0
            law = torch.distributions.Dirichlet(row[active]*concentration)
            samples[:, i, active] = law.sample((count,))
    return samples
