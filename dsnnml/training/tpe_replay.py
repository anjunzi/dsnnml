"""Internal serial finite-space TPE event replay. No persistence or training.

Callers must durably commit each returned event before requesting another one,
bind completed observations to checkpoints, and supply a cumulative-budget token.
This module does not authenticate observations or authorize production work.
"""

import copy
import hashlib
import json
import math


def _encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _validate(spec, history):
    keys = {"version", "optuna_version", "space", "seed", "startup_trials", "max_trials", "max_suggestions"}
    multi = isinstance(spec, dict) and spec.get("version") == "finite-tpe-multi-objective-replay-v1"
    if multi:
        keys.add("multi_objective")
    if not isinstance(spec, dict) or set(spec) != keys:
        raise ValueError("invalid TPE specification fields")
    if multi:
        from dsnnml.domain.cnn_search_objectives import validate_multi_objective

        validate_multi_objective(spec["multi_objective"])
    architecture_mode = spec["version"] == "finite-tpe-architecture-replay-v1" or (
        multi and isinstance(spec["space"], dict) and "component_definition" in spec["space"])
    if (spec["version"] not in {"finite-tpe-replay-v1", "finite-tpe-architecture-replay-v1",
                               "finite-tpe-multi-objective-replay-v1"}
            or spec["optuna_version"] != "4.5.0"):
        raise ValueError("unsupported TPE contract or Optuna version")
    for name, upper in (("seed", 2**32 - 1), ("startup_trials", 16), ("max_trials", 16), ("max_suggestions", 256)):
        if type(spec[name]) is not int or not (0 if name == "seed" else 1) <= spec[name] <= upper:
            raise ValueError("invalid TPE " + name)
    space = spec["space"]
    if not isinstance(space, dict) or not 1 <= len(space) <= 8:
        raise ValueError("TPE space must have 1..8 parameters")
    if architecture_mode and "component_definition" not in space:
        raise ValueError("architecture TPE requires component_definition choices")
    product = 1
    for name, choices in space.items():
        if not isinstance(name, str) or not name or len(name) > 64 or name != name.strip():
            raise ValueError("invalid TPE parameter name")
        if not isinstance(choices, list) or not 1 <= len(choices) <= 16:
            raise ValueError("TPE choices must have 1..16 values")
        identities = {}
        for value in choices:
            if architecture_mode and name == "component_definition":
                from dsnnml.domain.cnn_architecture import validate_cnn_definition

                definition = validate_cnn_definition(value)
                if _encoded(definition) != _encoded(value):
                    raise ValueError("TPE architecture choices must be canonical definitions")
                key = (definition["component_id"], definition["component_version"])
                digest = definition["definition_sha256"]
                if key in identities and identities[key] != digest:
                    raise ValueError("TPE component identity/version has conflicting definitions")
                identities[key] = digest
                continue
            if type(value) not in (str, int, float, bool) or (type(value) is str and len(value) > 256):
                raise ValueError("TPE choices must be bounded primitive values")
            if type(value) in (int, float) and (abs(value) > 2**53 or not math.isfinite(value)):
                raise ValueError("invalid numeric TPE choice")
        if any(value in choices[:i] for i, value in enumerate(choices)):
            raise ValueError("ambiguous or duplicate TPE choice")
        product *= len(choices)
    if product > 256 or spec["max_trials"] > product or spec["max_trials"] > spec["max_suggestions"]:
        raise ValueError("invalid finite TPE budget")
    if not isinstance(history, list) or len(history) > spec["max_suggestions"]:
        raise ValueError("invalid TPE history length")
    identity = hashlib.sha256(_encoded(spec).encode()).hexdigest()
    seen, completed = set(), 0
    for index, event in enumerate(history):
        if not isinstance(event, dict) or set(event) != {"identity", "number", "params", "kind", "value"}:
            raise ValueError("invalid TPE event fields")
        if event["identity"] != identity or type(event["number"]) is not int or event["number"] != index:
            raise ValueError("TPE event identity mismatch")
        params = event["params"]
        if not isinstance(params, dict) or set(params) != set(space):
            raise ValueError("TPE event parameters mismatch")
        for name, value in params.items():
            if not any(type(value) is type(choice) and value == choice
                       and (not isinstance(value, dict) or _encoded(value) == _encoded(choice))
                       for choice in space[name]):
                raise ValueError("TPE event parameter outside space")
        kind, value = event["kind"], event["value"]
        if kind not in ("completed", "duplicate", "pending", "failed"):
            raise ValueError("invalid TPE event kind")
        if kind == "completed":
            if multi:
                _validate_objective_vector(spec, value)
            elif type(value) not in (int, float) or abs(value) > 1e308 or not math.isfinite(value):
                raise ValueError("invalid TPE observation")
            completed += 1
        elif value is not None:
            raise ValueError("non-completed TPE event cannot have a score")
        if kind in ("pending", "failed") and index != len(history) - 1:
            raise ValueError("unfinished or failed TPE event must be last")
        key = _encoded(params)
        if (key in seen) != (kind == "duplicate"):
            raise ValueError("TPE duplicate classification mismatch")
        if len(seen) >= spec["max_trials"]:
            raise ValueError("TPE event after training budget reached")
        seen.add(key)
    return identity, seen, completed


def _validate_objective_vector(spec, value):
    """Validate values only; callers still must authenticate their numerical evidence."""
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("TPE multi-objective observation requires two ordered values")
    for name, number in zip(spec["multi_objective"]["objectives"], value):
        if name == "trainable_parameter_count":
            if type(number) is not int or not 1 <= number <= 2**53:
                raise ValueError("TPE parameter-count observation requires a positive exact integer")
        elif type(number) not in (int, float) or not 0 <= number <= 1e308 or not math.isfinite(number):
            raise ValueError("TPE MSE observation requires a finite nonnegative value")


def next_tpe_event(spec, history, *, cancellation_token=None):
    """Return one owned event or terminal reason; never evaluate an objective.

Scalar choices, or the explicit architecture contract's pinned CNN definitions,
and serial minimum-objective observations are covered. Architecture categories
use definition digests inside Optuna; returned events retain complete definitions.
Repeated suggestions consume suggestion budget, not a training slot. A failed
training event stops search; callers cannot turn it into a skipped observation.
"""
    identity, seen, completed = _validate(spec, history)
    spec, history = copy.deepcopy(spec), copy.deepcopy(history)

    def check():
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("tpe_replay_boundary")

    check()
    import optuna
    if optuna.__version__ != spec["optuna_version"]:
        raise ValueError("installed Optuna version differs from TPE identity")
    multi = spec["version"] == "finite-tpe-multi-objective-replay-v1"
    directions = {"directions": ["minimize", "minimize"]} if multi else {"direction": "minimize"}
    study = optuna.create_study(**directions, sampler=optuna.samplers.TPESampler(
        seed=spec["seed"], n_startup_trials=spec["startup_trials"], n_ei_candidates=24))

    def ask():
        check()
        trial = study.ask()
        params = {}
        for name in sorted(spec["space"]):
            choices = spec["space"][name]
            if (spec["version"] == "finite-tpe-architecture-replay-v1" or multi) and name == "component_definition":
                definitions = {value["definition_sha256"]: value for value in choices}
                selected = trial.suggest_categorical(name, list(definitions))
                params[name] = copy.deepcopy(definitions[selected])
            else:
                params[name] = trial.suggest_categorical(name, choices)
        check()
        return trial, params

    for event in history:
        trial, params = ask()
        if _encoded(params) != _encoded(event["params"]):
            raise ValueError("TPE suggestion history does not replay")
        if event["kind"] == "completed":
            study.tell(trial, event["value"])
        elif event["kind"] == "duplicate":
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
    check()
    if history and history[-1]["kind"] in ("pending", "failed"):
        return {"status": "resume_pending" if history[-1]["kind"] == "pending" else "failed",
                "event": history[-1]}
    if completed == spec["max_trials"]:
        return {"status": "complete", "event": None}
    if len(history) == spec["max_suggestions"]:
        return {"status": "suggestion_budget_exhausted", "event": None}
    trial, params = ask()
    return {"status": "append_event", "event": {"identity": identity, "number": trial.number,
            "params": params, "kind": "duplicate" if _encoded(params) in seen else "pending", "value": None}}
