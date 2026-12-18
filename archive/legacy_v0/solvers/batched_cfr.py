"""Full-tree, alternating CFR+ with exact information-set best responses."""
from typing import NamedTuple
import torch


class Game(NamedTuple):
    players: int
    mask: torch.Tensor
    utilities: torch.Tensor
    chance: torch.Tensor
    paths: torch.Tensor
    own: torch.Tensor
    last: torch.Tensor
    parent: torch.Tensor
    levels: tuple
    owner: torch.Tensor
    perfect_recall: bool


class Certificate(NamedTuple):
    gains: torch.Tensor
    exploitability: torch.Tensor
    epsilon: torch.Tensor


class Result(NamedTuple):
    policy: torch.Tensor
    utilities: torch.Tensor
    certificate: Certificate
    iterations: int


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _product(prob, paths):
    if paths.shape[1] == 0:
        return prob.new_ones((len(prob), len(paths)))
    padded = torch.cat((prob, prob.new_ones((len(prob), 1))), 1)
    factors = padded.index_select(1, paths.flatten()).reshape(len(prob), *paths.shape)
    return factors.prod(-1)


def prepare(tree, batch, device=None):
    """Validate contracts on CPU, then transfer static indices and batch once."""
    chance, mask, u = (v.detach().cpu() for v in batch)
    b = len(mask)
    if (not b or mask.shape != (b, len(tree.histories), tree.width) or mask.dtype != torch.bool
            or chance.shape != (b, len(tree.chance_parent)) or u.ndim != 4
            or u.shape[:3] != (b, len(tree.terminal_nodes), tree.players) or not u.shape[3]
            or not torch.isfinite(u).all()):
        raise ValueError("Invalid batch dimensions, mask type or utilities")
    totals = chance.new_zeros((b, len(tree.chance_nodes))).index_add_(1, tree.chance_parent, chance)
    if (not torch.isfinite(chance).all() or (chance < 0).any()
            or not torch.allclose(totals, torch.ones_like(totals), atol=1e-7, rtol=0)):
        raise ValueError("Invalid chance law")
    info_mask = mask[:, tree.info_nodes]
    support = torch.arange(tree.width) < torch.tensor([len(tree.actions[n]) for n in tree.info_nodes])[:, None]
    if ((info_mask & ~support).any() or not info_mask.any(-1).all()
            or not torch.equal(mask[:, tree.decision_nodes],
                               info_mask[:, tree.infoset_id[tree.decision_nodes]])):
        raise ValueError("Inconsistent, empty or out-of-support information-set mask")
    device = torch.device(device or default_device())
    dtype = torch.float32 if device.type == "mps" else torch.float64
    return Game(tree.players, info_mask.to(device), u.to(device, dtype),
                _product(chance.to(device, dtype), tree.chance_paths.to(device)),
                tree.decision_paths.to(device), tree.own_paths.to(device),
                tree.last_sequence.to(device), tree.sequence_parent.to(device),
                tuple(ids.to(device) for ids in reversed(tree.levels)),
                tree.info_owner.to(device), tree.perfect_recall)


def scalarize(terminal_utilities, weights):
    """Weights [P,D] or [B,P,D]. No implicit choice of objective."""
    w = torch.as_tensor(weights, dtype=terminal_utilities.dtype, device=terminal_utilities.device)
    if w.shape not in (terminal_utilities.shape[2:], terminal_utilities.shape[:1]+terminal_utilities.shape[2:]):
        raise ValueError("Expected per-player utility weights")
    return (terminal_utilities*w.unsqueeze(-3)).sum(-1)


def _scores(g, weights, objective):
    scores = objective(g.utilities, weights)
    if scores.shape != g.utilities.shape[:-1] or not torch.isfinite(scores).all():
        raise ValueError("Expected finite scalar scores per terminal and player")
    return scores


def _check(g, policy):
    if (policy.shape != g.mask.shape or not torch.isfinite(policy).all()
            or (policy < 0).any() or (policy.masked_fill(g.mask, 0) != 0).any()
            or ((policy.sum(-1)-1).abs() > 1e-6).any()):
        raise ValueError("Invalid policy or mass on illegal action")


def _normalize(amount, mask):
    valid = amount.masked_fill(~mask, 0)
    valid = torch.where(valid.sum(-1, keepdim=True) > 0, valid, mask.to(amount.dtype))
    return valid / valid.sum(-1, keepdim=True)


def uniform_policy(g):
    return _normalize(g.utilities.new_zeros(g.mask.shape), g.mask)


def terminal_distribution(g, policy):
    _check(g, policy)
    return g.chance * _product(policy.flatten(1), g.paths)


def evaluate(g, policy):
    """Forward evaluation of any feasible behavioral kernel, without scalarization."""
    return (terminal_distribution(g, policy)[:, :, None, None]*g.utilities).sum(1)


def _sweep(g, policy, scores, best=False):
    # Slot i*A+a represents the player's own sequence ending at (i,a).
    # Each player also has an empty sequence at the end of the slot array.
    b, count, width = policy.shape
    own = _product(policy.flatten(1), g.own)
    realization = torch.cat(((own.unsqueeze(-1)*policy).flatten(1),
                             policy.new_ones((b, g.players))), dim=1)
    reach = realization.index_select(1, g.last.flatten()).reshape(b, -1, g.players)
    # Counterfactual reach excludes just the acting player, even at zero reach.
    other = torch.stack([torch.cat((reach[:, :, :p], reach[:, :, p+1:]), 2).prod(2)
                         for p in range(g.players)], dim=2) if g.players > 1 else torch.ones_like(reach)
    cf = scores * g.chance.unsqueeze(-1) * other
    values = torch.zeros_like(realization).index_add_(1, g.last.flatten(), cf.flatten(1))
    q = values[:, :count*width].reshape(b, count, width)
    # Work backwards over own decision depths, never over batch members.
    for ids in g.levels:
        v = q.index_select(1, ids)
        if best:
            v = v.masked_fill(~g.mask.index_select(1, ids), -torch.inf).amax(2)
        else:
            v = (v*policy.index_select(1, ids)).sum(2)
        values.index_add_(1, g.parent.index_select(0, ids), v)
    if best:
        return values[:, -g.players:]
    return q-(policy*q).sum(-1, keepdim=True), own


def _certificate(g, policy, scores):
    br = _sweep(g, policy, scores, best=True)
    on_policy = (terminal_distribution(g, policy).unsqueeze(-1)*scores).sum(1)
    gains = (br-on_policy).clamp_min(0)
    return Certificate(gains, gains.sum(1)/2, gains.amax(1))


def exploitability(g, policy, weights, objective=scalarize):
    """Half NashConv and max unilateral deviation gain (epsilon-Nash test)."""
    if not g.perfect_recall:
        raise ValueError("Exact best response requires perfect recall")
    return _certificate(g, policy, _scores(g, weights, objective))


@torch.no_grad()
def solve(g, weights, *, objective=scalarize, iterations=1000, tolerance=1e-4, check_every=50,
          method="cfr+"):
    """Alternating CFR+ or discounted CFR with positive/negative powers 1.5/0
    and quadratic policy weights. Stopping always uses the unscaled payoff.
    """
    if method not in ("cfr+", "dcfr"):
        raise ValueError("Unknown regret update")
    if not g.perfect_recall:
        raise ValueError("This projection loses perfect recall. Use evaluate instead.")
    if iterations < 1 or check_every < 1 or tolerance < 0:
        raise ValueError("Invalid iteration or tolerance settings")
    scores = _scores(g, weights, objective)
    # Scale out utility units. Suppress cancellation noise at tied actions
    # before regret matching can amplify one ulp into a pure policy.
    scale = scores.abs().amax(1, keepdim=True)
    scaled = scores / torch.where(scale > 0, scale, torch.ones_like(scale))
    roundoff = 16*torch.finfo(scores.dtype).eps
    regrets = scores.new_zeros(g.mask.shape)
    average = torch.zeros_like(regrets)
    policy = uniform_policy(g)
    owners = [(g.owner == player)[None, :, None] for player in range(g.players)]
    for step in range(1, iterations+1):
        if method == "dcfr":
            # Discount previous cumulative regrets before adding this sweep.
            power = (step-1)**1.5
            regrets *= torch.where(regrets > 0, power/(power+1), .5)
        for acting in owners:
            advantage, _ = _sweep(g, policy, scaled)
            advantage = advantage.masked_fill(advantage.abs() <= roundoff, 0)
            updated = regrets+advantage
            if method == "cfr+":
                updated.clamp_min_(0)
            regrets = torch.where(acting, updated, regrets)
            regrets.masked_fill_(~g.mask, 0)
            policy = _normalize(regrets.clamp_min(0), g.mask)
        reach = _product(policy.flatten(1), g.own)
        average.add_(reach.unsqueeze(-1)*policy, alpha=step if method == "cfr+" else step**2)
        if step % check_every == 0 or step == iterations:
            result = _normalize(average, g.mask)
            cert = _certificate(g, result, scores)
            if (cert.epsilon < tolerance).all() and (cert.exploitability < tolerance).all():
                break
    return Result(result, evaluate(g, result), cert, step)
