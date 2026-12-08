"""Independent hypothetical continuations of a frozen Figure 2 weight state."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from theory_check.common.spherical import indexed_key, train_segment


@partial(jax.jit, static_argnames=("rule", "steps"))
def fork_rates(weights, pairs, root, indices, *, rule, steps):
    """Return Ns/steps times each fork's selected-pair change from the same W.

    Each indexed input stream starts at the frozen weights. Training is sequential
    within a fork; all pairs share that fork's full-network continuation.
    """
    r, s = pairs.T
    initial = jnp.sum(weights[r] * weights[s], axis=-1)

    def one(index):
        end = train_segment(weights, indexed_key(root, index), 0,
                            rule=rule, condition="shared", steps=steps)
        return (rule.ns / steps) * (jnp.sum(end[r] * end[s], axis=-1) - initial)

    return jax.vmap(one)(indices)


def measure_forks(weights, pairs, root, rule, forks, steps, batch_size):
    """Stream the conditional mean and sample SE without saving fork trajectories."""
    if forks < 2 or steps < 1 or batch_size < 1:
        raise ValueError("Use >= 2 forks and positive fork steps/batch size")
    weights, pairs = jnp.asarray(weights), jnp.asarray(pairs, dtype=jnp.int32)
    mean, m2 = np.zeros(len(pairs)), np.zeros(len(pairs))
    count = 0
    while count < forks:
        size = min(batch_size, forks - count)
        indices = jnp.arange(count, count + size, dtype=jnp.uint32)
        rates = np.asarray(fork_rates(weights, pairs, root, indices, rule=rule, steps=steps), dtype=float)
        if not np.isfinite(rates).all():
            raise FloatingPointError("Nonfinite fork overlap increments")
        batch_mean = rates.mean(axis=0)
        delta = batch_mean - mean
        total = count + size
        m2 += np.sum((rates - batch_mean)**2, axis=0) + delta**2 * count * size / total
        mean += delta * size / total
        count = total
    std = np.sqrt(m2 / (forks - 1))
    return dict(mean=mean, se=std / np.sqrt(forks), std=std)
