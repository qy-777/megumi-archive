"""CPU-only maximum tree compilation. Histories and action labels are hashable."""
from typing import NamedTuple
import torch

CHANCE, TERMINAL = -1, -2


class Tree(NamedTuple):
    players: int
    histories: tuple
    actions: tuple
    infosets: tuple
    parent_idx: torch.Tensor
    child_idx: torch.Tensor
    node_player: torch.Tensor
    infoset_id: torch.Tensor
    is_chance: torch.Tensor
    is_terminal: torch.Tensor
    terminal_nodes: torch.Tensor
    chance_nodes: tuple
    decision_nodes: torch.Tensor
    info_nodes: torch.Tensor
    info_owner: torch.Tensor
    width: int
    chance_paths: torch.Tensor
    chance_parent: torch.Tensor
    decision_paths: torch.Tensor
    own_paths: torch.Tensor
    last_sequence: torch.Tensor
    sequence_parent: torch.Tensor
    levels: tuple
    perfect_recall: bool


class Batch(NamedTuple):
    chance_probs: torch.Tensor
    legal_action_mask: torch.Tensor
    terminal_utilities: torch.Tensor


def get_infoset_id(H_t, player):
    """Full-information reference. Pass a private history projection for play."""
    return H_t


def _pad(paths, fill):
    width = max(map(len, paths), default=0)
    return torch.tensor([list(path)+[fill]*(width-len(path)) for path in paths],
                        dtype=torch.long).reshape(len(paths), width)


def compile_tree(players, expand, get_infoset_id=get_infoset_id, initial=()):
    """expand(history) -> (player or CHANCE or TERMINAL, all action labels).

    Every label is appended to the immutable history. Neither budget masks
    nor chance probabilities prune edges. Projected keys are player-local.
    """
    if players < 1:
        raise ValueError("Expected at least one player")
    histories, actions, owners, ids = [initial], [], [], []
    parents, chance_nodes, chance_parent = [], [], []
    chance_paths, decision_paths = [()], [()]
    info_nodes, info_keys, lookup = [], [], {}
    for n, h in enumerate(histories):
        owner, labels = expand(h)
        labels = tuple(labels)
        if (owner not in range(TERMINAL, players) or (owner == TERMINAL) != (not labels)
                or len(set(labels)) != len(labels)):
            raise ValueError("Invalid player or action support")
        owners.append(owner)
        actions.append(labels)
        info = -1
        if owner >= 0:
            key = (owner, get_infoset_id(h, owner))
            if key not in lookup:
                lookup[key] = len(info_nodes)
                info_keys.append(key)
                info_nodes.append(n)
            info = lookup[key]
            if actions[info_nodes[info]] != labels:
                raise ValueError("Inconsistent action labels within information set")
        ids.append(info)
        if owner == CHANCE:
            chance_nodes.append(n)
        for a, label in enumerate(labels):
            histories.append(h+(label,))
            parents.append(n)
            chance_paths.append(chance_paths[n]+((len(chance_parent),) if owner == CHANCE else ()))
            decision_paths.append(decision_paths[n]+(((info, a),) if owner >= 0 else ()))
            if owner == CHANCE:
                chance_parent.append(len(chance_nodes)-1)

    index = lambda data: torch.tensor(data, dtype=torch.long)
    width = max((len(actions[n]) for n in info_nodes), default=1)
    end = len(info_nodes)*width
    owner_ids = [owners[n] for n in info_nodes]
    own = [None]*len(info_nodes)
    decisions, terminals, last = [], [], []
    perfect = True
    for n, player in enumerate(owners):
        if player == CHANCE:
            continue
        seq = [() for _ in range(players)]
        for info, a in decision_paths[n]:
            seq[owner_ids[info]] += (info*width+a,)
        if player == TERMINAL:
            terminals.append(n)
            last.append([path[-1] if path else end+i for i, path in enumerate(seq)])
        else:
            decisions.append(n)
            info = ids[n]
            if own[info] is None:
                own[info] = seq[player]
            perfect &= own[info] == seq[player]
    levels = tuple(index([i for i, path in enumerate(own) if len(path) == depth])
                   for depth in range(max(map(len, own), default=-1)+1))
    node_player = index(owners)
    return Tree(players, tuple(histories), tuple(actions), tuple(info_keys),
                index(parents), torch.arange(1, len(histories)), node_player, index(ids),
                node_player == CHANCE, node_player == TERMINAL, index(terminals),
                tuple(chance_nodes), index(decisions), index(info_nodes), index(owner_ids), width,
                _pad([chance_paths[n] for n in terminals], len(chance_parent)), index(chance_parent),
                _pad([[i*width+a for i, a in decision_paths[n]] for n in terminals], end),
                _pad(own, end), index(last),
                index([path[-1] if path else end+owner_ids[i] for i, path in enumerate(own)]),
                levels, perfect)


def pack_batch(tree, configs, chance, legal, utility):
    """Evaluate scenario callbacks against the compiled support, never re-expand."""
    configs = tuple(configs)
    if not configs:
        raise ValueError("Empty batch")
    mask = torch.zeros((len(configs), len(tree.histories), tree.width), dtype=torch.bool)
    probs, payoffs = [], []
    for b, cfg in enumerate(configs):
        row = []
        for n in tree.chance_nodes:
            law = chance(tree.histories[n], cfg)
            if not law.keys() <= set(tree.actions[n]):
                raise ValueError("Chance event outside compiled support")
            row.extend(law.get(event, 0.) for event in tree.actions[n])
        probs.append(row)
        for n in tree.decision_nodes.tolist():
            flags = tuple(legal(tree.histories[n], cfg))
            if len(flags) != len(tree.actions[n]) or any(type(x) is not bool for x in flags):
                raise ValueError("Expected one Boolean per action")
            mask[b, n, :len(flags)] = torch.tensor(flags)
        payoffs.append([utility(tree.histories[n], cfg) for n in tree.terminal_nodes.tolist()])
    return Batch(torch.tensor(probs, dtype=torch.float64), mask,
                 torch.tensor(payoffs, dtype=torch.float64))
