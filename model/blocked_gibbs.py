"""JAX implementation of a blocked Gibbs sampler. Inspired by the Murphy book section 29.4.4.1 page 996."""

from functools import partial

import jax
import jax.numpy as jnp
from jax.lax import lgamma
from jax.scipy.stats import multivariate_normal
from numpyro.distributions.continuous import _batch_mahalanobis, tri_logabsdet
from tqdm import trange

from .forward_backward import forward_backward_algorithm
from .initialization import init_kmeans, init_random
from .jax_choldate import chol_rank1
from .utils import flatten_repr, unflatten_repr

EPS = jnp.finfo("float32").eps


def mn_logprob(x, mu, cov_chol):
    M = _batch_mahalanobis(cov_chol, x - mu)
    half_log_det = tri_logabsdet(cov_chol)
    normalize_term = half_log_det + 0.5 * cov_chol.shape[-1] * jnp.log(2 * jnp.pi)
    return -0.5 * M - normalize_term


def sample_z(key, z, x, i_span, params, prior):
    emission_loglik = vmap(partial(mn_logprob, x=x))(
        mu=params["mu"], cov_chol=params["cov_chol"]
    )
    pass


def _gibbs_step(key, idx, i_span, x, z, n_spans, params, prior):
    key, subkey = jax.random.split(key)
    params = sample_z(subkey, z, x, i_span, params, prior)
    key, subkey = jax.random.split(key)
    params = sample_w(subkey, z, x, params, prior)
    key, subkey = jax.random.split(key)
    params = sample_A(subkey, z, x, params, prior)
    key, subkey = jax.random.split(key)
    params = sample_mu(subkey, z, x, params, prior)
    key, subkey = jax.random.split(key)
    params = sample_cov(subkey, z, x, params, prior)
    return params, z


def blocked_gibbs_sampler(X, n_topics, prior, n_iter, init_method, seed):
    key = jax.random.key(seed)
    random_state = seed
    if init_method == "kmeans":
        params, Z = init_kmeans(X, n_topics, prior, random_state)
    else:
        params, Z = init_random(X, n_topics, prior, random_state)
    x, lengths = flatten_repr(X)
    n_spans = jnp.repeat(lengths, lengths)
    z, lengths = flatten_repr(Z)
    lengths = jnp.array(lengths)
    z = jnp.array(z)
    i_span = jnp.concatenate([jnp.arange(z.shape[0]) for z in Z])
    params = {key: jnp.array(val) for key, val in params.items()}
    x = jnp.array(x)

    def _loop_body(idx, val):
        key, params, z = val
        key, subkey = jax.random.split(key)
        params, z = _gibbs_step(
            subkey, idx, i_span[idx], x, z, n_spans[idx], params, prior
        )
        return (key, params, z)

    @jax.jit
    def _one_iter(i_iter, val):
        key, params, z = jax.lax.fori_loop(0, x.shape[0], _loop_body, init_val=val)
        return key, params, z

    for i_iter in trange(n_iter, desc="Running Gibbs sampler iterations."):
        key, params, z = jax.block_until_ready(_one_iter(i_iter, (key, params, z)))
    return params, z
