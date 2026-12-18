"""Two periods: choose a value, then guess from a private interpretation."""
from time import perf_counter
from typing import NamedTuple
import torch

from core.channel import channel_compose, noise_kernels, symmetric, visibility_kernel
from core.efg_compiler import CHANCE, TERMINAL, compile_tree, pack_batch
from solvers.batched_cfr import prepare, solve, exploitability, default_device


class Setting(NamedTuple):
    budget: int = 1
    visibility: float = .75
    fidelity: float = .8
    full_visibility: bool = False


def chance(history, cfg):
    a, = history
    path = (0, 1)
    law = visibility_kernel((), history, dict(paths=(path,), full_visibility=cfg.full_visibility,
        visibility={(True,): cfg.visibility, (False,): 1-cfg.visibility}))
    # Include impossible events to keep support identical across treatments.
    discovery = {(flag,): law.get((flag,), 0.) for flag in (False, True)}
    channels = {path: lambda h, actions, shock: (
        symmetric(2, cfg.fidelity), symmetric(2, .5 if shock else 1.),
        symmetric(2, .9))}
    result = {}
    for shock, mass in ((False, .75), (True, .25)):
        kernels = noise_kernels((), history, shock, *path, channels)
        outcomes = channel_compose(discovery, *({1: m} for m in kernels), values={1: a})
        for (observation,), p in outcomes.items():
            result[shock, observation] = mass*p
    return result


def expand(history):
    if not history:
        return 0, (0, 1)
    if len(history) == 1:
        return CHANCE, tuple(chance(history, Setting()))
    if len(history) == 2:
        return 1, (0, 1)
    return TERMINAL, ()


def projection(history, player):
    if player == 0:
        return ()
    # Receiver sees only y. Neither action, shock nor intermediate signals leak.
    return (history[1][1].interpreted,)


def legal(history, cfg):
    return (True, cfg.budget >= 1) if not history else (True, True)


def utility(history, cfg):
    a, (_, obs), guess = history
    score = 1. if a == guess else -1.
    return ((-score, cfg.budget-a), (score, float(obs.interpreted is not None)))


WEIGHTS = ((1., 0.), (1., 0.))


def toy_batch(size=64):
    tree = compile_tree(2, expand, projection)
    configs = [Setting(int(i < size//2), .5+.4*(i%8)/7, .55+.4*((i//8)%4)/3,
                        i%8 == 7) for i in range(size)]
    return tree, pack_batch(tree, configs, chance, legal, utility)


def benchmark(device=None):
    device = device or default_device()
    start = perf_counter()
    tree, batch = toy_batch()
    game = prepare(tree, batch, device)
    def sync():
        if device == "cuda":
            torch.cuda.synchronize()
        if device == "mps":
            torch.mps.synchronize()
    sync()
    ready = perf_counter()
    result = solve(game, WEIGHTS, iterations=2000, check_every=25)
    sync()
    end = perf_counter()
    pi = result.policy.cpu().double()
    assert torch.count_nonzero(pi[32:, 0, 1]) == 0
    reference = prepare(tree, batch, "cpu")
    cert = exploitability(reference, pi/pi.sum(-1, keepdim=True), WEIGHTS)
    print(f"device={device} batch=64 nodes={len(tree.histories)} terminals={len(tree.terminal_nodes)} "
          f"iterations={result.iterations} prepare={ready-start:.4f}s solve={end-ready:.4f}s "
          f"total={end-start:.4f}s max_exploitability={result.certificate.exploitability.max().item():.10g} "
          f"fp64_exploitability={cert.exploitability.max().item():.10g} "
          f"fp64_epsilon={cert.epsilon.max().item():.10g}")
    assert max(cert.exploitability.max(), cert.epsilon.max(), result.certificate.epsilon.max(),
               result.certificate.exploitability.max()) < 1e-4
    return result


if __name__ == "__main__":
    benchmark()
