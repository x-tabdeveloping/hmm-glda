import jax
import jax.numpy as jnp


def flatten_repr(A: list[jax.Array]):
    lengths = [a.shape[0] for a in A]
    flat_A = jnp.concatenate([a for a in A if (a.shape[0] > 0)], axis=0)
    return flat_A, jnp.array(lengths)


def unflatten_repr(flat_A, lengths):
    cumlen = jnp.cumsum(jnp.concatenate([jnp.array([0]), lengths]))
    A = []
    for i, l in enumerate(lengths):
        start = cumlen[i]
        A.append(flat_A[start : start + l])
    return A
