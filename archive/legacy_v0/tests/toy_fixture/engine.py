"""Versioned JSON boundary for desktop clients and web backends."""
import math
from functools import lru_cache
import torch

from core.efg_compiler import compile_tree, pack_batch
from scenarios import minimal_toy as toy
from solvers.batched_cfr import prepare, evaluate, solve, uniform_policy


@lru_cache(maxsize=1)
def _tree():
    return compile_tree(2, toy.expand, toy.projection)


def describe():
    tree = _tree()
    return {
        "version": 1, "scenario": "minimal_toy", "max_batch": 256,
        "modes": ["preview", "evaluate", "solve"], "methods": ["cfr+", "dcfr"],
        "defaults": toy.Setting()._asdict(),
        "parameters": {
            "budget": {"type": "integer", "min": 0, "max": 1000000},
            "visibility": {"type": "number", "min": 0, "max": 1},
            "fidelity": {"type": "number", "min": 0, "max": 1},
            "full_visibility": {"type": "boolean"},
        },
        "default_weights": [list(w) for w in toy.WEIGHTS],
        "utility_dimensions": [["score", "remaining_budget"], ["score", "detected"]],
        "infosets": [
            {"id": i, "player": player, "observation": list(key),
             "actions": list(tree.actions[tree.info_nodes[i]])}
            for i, (player, key) in enumerate(tree.infosets)
        ],
    }


def _setting(data, fields):
    if not isinstance(data, dict) or data.keys()-fields.keys():
        raise ValueError("Expected a settings object with known parameters")
    for key, val in data.items():
        rule = fields[key]
        types = {"boolean": (bool,), "integer": (int,), "number": (float, int)}
        if type(val) not in types[rule["type"]] or (
                "min" in rule and not rule["min"] <= val <= rule["max"]):
            raise ValueError("Invalid parameter: "+key)
    return toy.Setting(**data)


def _array(data, shape, game):
    def valid(x, dims):
        if not dims:
            return type(x) in (int, float) and math.isfinite(x)
        return isinstance(x, list) and len(x) == dims[0] and all(valid(y, dims[1:]) for y in x)
    if not valid(data, shape):
        raise ValueError("Expected a finite numeric array of shape "+str(tuple(shape)))
    return game.utilities.new_tensor(data)


def run(request, *, device=None):
    """The device is chosen by the host, never by remote callers."""
    if not isinstance(request, dict):
        raise ValueError("Expected a request object")
    spec = describe()
    mode = request.get("mode", "preview")
    if mode not in spec["modes"]:
        raise ValueError("Unknown mode")
    options = {"preview": set(), "evaluate": {"policy"},
               "solve": {"weights", "method", "iterations"}}[mode]
    if request.keys()-options-{"mode", "cases"}:
        raise ValueError("Unexpected options for "+mode)
    cases = request.get("cases", [{}])
    if not isinstance(cases, list) or not 1 <= len(cases) <= spec["max_batch"]:
        raise ValueError("Invalid batch size")
    tree = _tree()
    configs = [_setting(c, spec["parameters"]) for c in cases]
    batch = pack_batch(tree, configs, toy.chance, toy.legal, toy.utility)
    g = prepare(tree, batch, device)
    output = {"version": 1, "scenario": spec["scenario"], "mode": mode,
              "device": str(g.utilities.device), "legal": g.mask.tolist()}
    if mode == "solve":
        steps = request.get("iterations", 1000)
        method = request.get("method", "cfr+")
        if type(steps) is not int or not 1 <= steps <= 10000 or method not in spec["methods"]:
            raise ValueError("Invalid iterations or method")
        weights = _array(request.get("weights", spec["default_weights"]), g.utilities.shape[2:], g)
        result = solve(g, weights, iterations=steps, method=method)
        policy, utility = result.policy, result.utilities
        cert = result.certificate
        output.update(iterations=result.iterations, method=method, weights=weights.tolist(),
                      gains=cert.gains.tolist(), epsilon=cert.epsilon.tolist(),
                      exploitability=cert.exploitability.tolist(),
                      converged=((cert.epsilon < 1e-4) & (cert.exploitability < 1e-4)).tolist())
    else:
        policy = (uniform_policy(g) if mode == "preview" else
                  _array(request.get("policy"), g.mask.shape, g))
        utility = evaluate(g, policy)
    output.update(policy=policy.tolist(), utilities=utility.tolist())
    return output
