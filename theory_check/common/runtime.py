"""Shared metadata writing and indexed random-stream identities."""

import json
from pathlib import Path

import jax

from theory_check.common.spherical import indexed_key


def write_json(path, value):
    """Write readable, standards-compliant run metadata."""
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def stream_key(seed, nd, condition, stream):
    """Use paired streams across rules, independent streams across purposes."""
    key = jax.random.PRNGKey(seed)
    for value in (nd, 0 if condition == "independent" else 1, stream):
        key = indexed_key(key, value)
    return key


