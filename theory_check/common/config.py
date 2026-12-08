"""Common validation for explicit theory-check learning parameters."""

import numpy as np

from theory_check.common.spherical import RULE_NAMES, SUPPORTED_ND, Rule


def positive_integer(value, name, minimum=1):
    """Reject booleans and fractional counts rather than silently truncating."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def resolve_condition(raw):
    """Require one independent or fully shared input condition."""
    condition = raw.get("condition")
    if not isinstance(condition, str) or condition not in ("independent", "shared"):
        raise ValueError('Specify exactly one condition: "independent" or "shared"')
    return condition


def validate_indices(values, name):
    """Validate a nonempty list of unique uint32 stream identities."""
    if not isinstance(values, list) or not values:
        raise ValueError(f"{name} must be a nonempty list")
    for value in values:
        positive_integer(value, name, 0)
        if value >= 2**32:
            raise ValueError(f"{name} must fit uint32 stream indices")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must be unique")


def resolve_dtype(raw):
    """Validate simulation precision without changing global JAX settings."""
    dtype = raw.get("dtype", "float64")
    if dtype not in ("float32", "float64"):
        raise ValueError("dtype must be float32 or float64")
    return dtype


def resolve_rules(raw):
    """Resolve enabled rules and their fixed 60,000-synapse architectures."""
    rules, missing, names = [], [], set()
    if not isinstance(raw.get("rules", []), list):
        raise ValueError("rules must be a list of JSON objects")
    for item in raw.get("rules", []):
        if not isinstance(item, dict) or not isinstance(item.get("enabled", True), bool):
            raise ValueError("Each rule must be an object with optional boolean enabled")
        if not item.get("enabled", True):
            continue
        unknown = set(item) - {"name", "enabled", "nd", "n", "b", "kappa", "eta", "beta_select", "beta_decay"}
        if unknown:
            raise ValueError(f"Unknown rule fields: {sorted(unknown)}")
        name = item.get("name")
        if not isinstance(name, str) or name not in RULE_NAMES or name in names:
            raise ValueError(f"Unknown or duplicate rule name: {name}")
        names.add(name)
        nd = positive_integer(item.get("nd", raw.get("nd", 100)), "nd")
        if nd not in SUPPORTED_ND:
            raise ValueError(f"Unsupported nd={nd}")
        n = item.get("n", raw.get("n", 10))
        if isinstance(n, bool) or not isinstance(n, (float, int)) or not np.isfinite(n) or not 0 < n <= nd:
            raise ValueError(f"{name}: n must be in (0, nd]")
        if name in ("nwta", "nwta_decay") and n != int(n):
            raise ValueError("nwta requires integer n")
        required = ("eta", "beta_select") if name.startswith("softmax") else ("b", "kappa")
        if name.endswith("_decay"):
            required += ("beta_decay",)
        params = {}
        for key in required:
            value = item.get(key)
            if value is None:
                missing.append(f"{name}.{key}")
            elif isinstance(value, bool) or not isinstance(value, (float, int)) or not np.isfinite(value):
                raise ValueError(f"{name}.{key} must be finite")
            else:
                params[key] = float(value)
        if "eta" in params and params["eta"] <= 0:
            raise ValueError("eta must be positive")
        if "beta_select" in params and params["beta_select"] < 0:
            raise ValueError("beta_select must be nonnegative")
        if "kappa" in params and params["kappa"] < 0:
            raise ValueError("kappa must be nonnegative")
        unused = set(item) & ({"b", "kappa", "eta", "beta_select", "beta_decay"} - set(required))
        if any(item[key] is not None for key in unused):
            raise ValueError(f"{name}: unused learning parameters {sorted(unused)}")
        rules.append(Rule(name, nd, 60000 // nd, n=n, **params))
    if not rules:
        raise ValueError("Enable at least one rule with explicit learning parameters")
    if missing:
        raise ValueError("Supply fixed learning parameters: " + ", ".join(missing))
    return rules
