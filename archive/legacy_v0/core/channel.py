"""Conditional observation along directed paths. Value indices are zero-based."""

from math import fsum, isclose, isfinite, prod
from itertools import product
from random import random
from typing import NamedTuple, Optional


class Kernels(NamedTuple):
    out: tuple
    base: tuple
    decode: tuple


class Observation(NamedTuple):
    expressed: Optional[int]
    received: Optional[int]
    interpreted: Optional[int]


def with_contact(kernels, content_vis, layer="decode"):
    """Append absorbing contact symbol K to each layer. None stays off-channel."""
    if layer not in Kernels._fields or not 0 <= content_vis <= 1:
        raise ValueError("Expected a channel layer and visibility in [0, 1]")

    def extend(matrix, q):
        rows = tuple(tuple(q * p for p in row) + (1 - q,) for row in matrix)
        return rows + ((0.,) * len(matrix) + (1.,),)

    return Kernels(*(extend(matrix, content_vis if name == layer else 1.)
                     for name, matrix in zip(Kernels._fields, kernels)))


def noise_kernels(H_t, a_t, xi_t, sender_i=None, receiver_j=None, config=None):
    """Resolve three K-by-K matrices for one ordered pair.

    config maps (sender, receiver) to an (out, base, in) triple or a
    callable returning that triple given (H_t, a_t, xi_t). No averaging
    across recipients or senders is performed.
    """
    # Four-argument form returns three maps keyed by (sender, receiver).
    if config is None and receiver_j is None:
        config, sender_i = sender_i, None
    if sender_i is None and receiver_j is None:
        pairs = {pair: noise_kernels(H_t, a_t, xi_t, *pair, config)
                 for pair in config}
        return tuple({pair: triple[k] for pair, triple in pairs.items()} for k in range(3))
    spec = config[sender_i, receiver_j]
    matrices = spec(H_t, a_t, xi_t) if callable(spec) else spec
    out, base, decode = matrices
    k = len(out)
    if not k:
        raise ValueError("Empty value space")

    def checked(matrix):
        rows = tuple(tuple(row) for row in matrix)
        if len(rows) != k or any(
            len(row) != k or any(not isfinite(p) or p < 0 or p > 1 for p in row)
            or not isclose(fsum(row), 1, abs_tol=1e-12, rel_tol=0)
            for row in rows
        ):
            raise ValueError("Expected K-by-K row-stochastic matrices")
        return rows

    return Kernels(checked(out), checked(base), checked(decode))


def _quantile(row, draw):
    if not 0 <= draw < 1:
        raise ValueError("Draw must lie in [0, 1)")
    cumulative = 0.0
    for index, mass in enumerate(row):
        cumulative += mass
        if draw < cumulative:
            return index
    # Roundoff in a validated row must not select a trailing zero.
    return max(i for i, mass in enumerate(row) if mass)


def sample_broadcast(H_t, a_t, xi_t, sender_i, values, config, *,
                    broadcast_corr=True, rng=random):
    """Sample one sender's broadcast. Return receiver -> Observation.

    values maps recipients to action value indices, or None for undetected
    actions. The caller draws detection separately. A common quantile
    couples expression only. Transmission and decoding use fresh draws.
    """
    result = {}
    shared = None
    size = None
    for j, value in values.items():
        if value is None:
            result[j] = Observation(None, None, None)
            continue
        out, base, decode = noise_kernels(H_t, a_t, xi_t, sender_i, j, config)
        if size is None:
            size = len(out)
        if len(out) != size or not isinstance(value, int) or not 0 <= value < size:
            raise ValueError("Expected a common alphabet and valid value indices")
        if broadcast_corr and shared is None:
            shared = rng()
        x = _quantile(out[value], shared if broadcast_corr else rng())
        u = _quantile(base[x], rng())
        y = _quantile(decode[u], rng())
        result[j] = Observation(x, u, y)
    return result


def visibility_kernel(H_t, a_t, config):
    """Joint visibility law on tuples in the configured directed-path order."""
    n = len(config["paths"])
    if config.get("full_visibility", False):
        return {(True,) * n: 1.0}
    law = config["visibility"]
    law = law(H_t, a_t) if callable(law) else law
    if any(len(d) != n or any(type(x) is not bool for x in d)
           or not 0 <= p <= 1 for d, p in law.items()):
        raise ValueError("Invalid joint visibility law")
    if not isclose(fsum(law.values()), 1, rel_tol=0, abs_tol=1e-12):
        raise ValueError("Discovery probabilities must sum to one")
    return dict(law)


def symmetric(k, z):
    """F4. z is the identity mixture weight, not the diagonal probability."""
    if k < 1 or not 0 <= z <= 1:
        raise ValueError("Invalid alphabet or fidelity")
    return tuple(tuple((1-z)/k + z*(u == v) for v in range(k)) for u in range(k))


def accuracy(out, base, decode):
    """End-to-end correctness conditional on detection, uniform inputs."""
    k = len(out)
    return fsum(out[i][x]*base[x][r]*decode[r][i]
                for i in range(k) for x in range(k) for r in range(k))/k


def calibrate_iso_fidelity(M_out, M_base, M_in, target_Q):
    """F3. Keep identity layers fixed. Equal trace is not equal information."""
    raw = (M_out, M_base, M_in)
    mats = noise_kernels((), (), None, 0, 1, {(0, 1): raw})
    k = len(mats.out)
    if not 1/k <= target_Q <= 1:
        raise ValueError("Target outside [1/K, 1]")
    current = accuracy(*mats)
    if abs(current-target_Q) < 1e-13:
        return mats
    identity = symmetric(k, 1)
    anchor = identity if current < target_Q else symmetric(k, 0)
    # An identity-only input has no designated noisy layer.
    if all(m == identity for m in mats):
        raise ValueError("Specify at least one active noise layer")
    lo, hi = 0., 1.
    for _ in range(52):
        w = (lo+hi)/2
        candidate = Kernels(*(m if m == identity else tuple(
            tuple((1-w)*p+w*q for p, q in zip(row, dest))
            for row, dest in zip(m, anchor)) for m in mats))
        # Maintain a bracket even for nonmonotone asymmetric paths.
        if (accuracy(*candidate) < target_Q) == (current < target_Q):
            lo = w
        else:
            hi = w
    return candidate


def channel_compose(P_D, M_out, M_base, M_in, broadcast_corr=True, *, values):
    """Exact joint law of one broadcast, including zero-probability paths.

    Each layer maps recipient to its matrix for this sender. values maps
    recipients (in discovery order) to input indices. Each outcome is a
    tuple of Observation triples. Supply a single sender per call.
    """
    js = tuple(values)
    if not js:
        raise ValueError("No recipients")
    paths = tuple((0, j) for j in js)
    law = visibility_kernel((), (), dict(paths=paths, visibility=P_D))
    cfg = {(0, j): (M_out[j], M_base[j], M_in[j]) for j in js}
    matrices = [noise_kernels((), (), None, 0, j, cfg) for j in js]
    k = len(matrices[0].out)
    if any(len(m.out) != k or values[j] not in range(k) for j, m in zip(js, matrices)):
        raise ValueError("Inconsistent value space")
    none = Observation(None, None, None)
    outcomes = {}
    for detected, probability in law.items():
        active = [i for i, found in enumerate(detected) if found]
        rows = [matrices[i].out[values[js[i]]] for i in active]
        for xs in product(range(k), repeat=len(active)):
            if broadcast_corr and active:
                # Intersection length of common-uniform inverse-CDF intervals.
                lower = max(fsum(row[:x]) for row, x in zip(rows, xs))
                upper = min(fsum(row[:x+1]) for row, x in zip(rows, xs))
                mass = max(0., upper-lower)
            else:
                mass = prod(row[x] for row, x in zip(rows, xs))
            for pairs in product(range(k), repeat=2*len(active)):
                observations = [none]*len(js)
                p = probability*mass
                for pos, (i, x) in enumerate(zip(active, xs)):
                    u, y = pairs[2*pos:2*pos+2]
                    p *= matrices[i].base[x][u]*matrices[i].decode[u][y]
                    observations[i] = Observation(x, u, y)
                outcomes[tuple(observations)] = p
    return outcomes
