"""JAX implementation for the collapsed Gibbs sampler. Heavily insipired by the Gaussian-LDA paper."""

import random
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.lax import lgamma
from sklearn.cluster import KMeans
from tqdm import trange
from turftopic.late import flatten_repr, unflatten_repr

from .jax_choldate import chol_rank1

EPS = jnp.finfo("float32").eps


def n_transitions(z, n_topics):
    z = jnp.array(z, dtype="int32")
    n_trans = jnp.zeros((n_topics, n_topics))
    z_from, z_to = z[:-1], z[1:]
    n_trans = n_trans.at[z_from, z_to].add(1)
    return n_trans


@jax.jit
def dircat_logits(alpha):
    """Returns Dirichlet-Categorical logits."""
    n_dim = alpha.shape[0]
    alpha_sum = jnp.sum(alpha)
    norm_const = lgamma(alpha_sum) + lgamma(2.0) + lgamma(1 + alpha_sum)

    def _logpmf(x):
        return norm_const + jnp.sum(lgamma(x + alpha) - lgamma(alpha) - lgamma(x + 1))

    return jax.vmap(_logpmf)(jnp.eye(n_dim))


def multivariate_t_logpdf(x, nu, mu, cov_chol):
    p = mu.shape[0]
    scale = jnp.sqrt(1 / (nu - p + 1))
    cov_chol = scale * cov_chol
    df = nu - p + 1
    logdet = 2 * jnp.trace(jnp.log(cov_chol))
    b = x - mu
    # Getting L^(-1)b
    L_inv_b = jax.lax.linalg.triangular_solve(cov_chol, b)
    log_prob = (
        lgamma((df + p) / 2)
        - lgamma(df / 2)
        - p / 2 * jnp.log(df)
        - p / 2 * jnp.log(jnp.pi)
        - logdet / 2
        - (df + p) / 2 * jnp.log1p(jnp.sum(L_inv_b**2) / df)
    )
    return jnp.sum(log_prob)


def log_comp_posterior_predictive(x, params):
    """Log posterior predictive of x for each component"""
    return jax.vmap(partial(multivariate_t_logpdf, x=x))(
        nu=params["nu_k"], mu=params["mu_k"], cov_chol=params["cov_chol"]
    )


def init_from_z(X: list[jax.Array], Z: list[jax.Array], n_topics, prior):
    Z = [jnp.array(z, dtype="int32") for z in Z]
    lam_0 = prior["lam_0"]
    nu_0 = prior["nu_0"]
    cov_0 = prior["cov_0"]
    mu_0 = prior["mu_0"]
    n_trans = jnp.stack([n_transitions(z, n_topics) for z in Z]).sum(axis=0)
    n0 = jnp.zeros(n_topics)
    flat_X, lengths = flatten_repr(X)
    flat_Z, lengths = flatten_repr(Z)
    flat_X = jnp.array(flat_X)
    flat_Z = jnp.array(flat_Z, dtype="int32")
    S_k = jnp.zeros((n_topics, flat_X.shape[1]))
    for x, z in zip(X, Z):
        if len(z):
            n0 = n0.at[z[0]].add(1)
        for _x, _z in zip(x, z):
            S_k = S_k.at[_z, :].add(_x)
    N_k = jax.nn.one_hot(flat_Z, n_topics).sum(axis=0)
    cov_chol = []
    lam_k = []
    nu_k = []
    mu_k = []
    for i_topic in range(n_topics):
        lam = lam_0 + N_k[i_topic]
        nu = nu_0 + N_k[i_topic]
        X_topic = flat_X[flat_Z == i_topic]
        sample_mean = jnp.mean(X_topic, axis=0)
        mu = (lam_0 * mu_0 + N_k[i_topic] * sample_mean) / lam
        scaled_cov = jnp.cov(X_topic, rowvar=False, ddof=0) * N_k[i_topic]
        cov = (
            cov_0
            + scaled_cov
            + lam_0 * N_k[i_topic] / lam * jnp.outer(sample_mean - mu, sample_mean - mu)
        )
        cov_chol.append(jnp.linalg.cholesky(cov))
        lam_k.append(lam)
        mu_k.append(mu)
        nu_k.append(nu)
    return (
        dict(
            mu_k=jnp.stack(mu_k),
            cov_chol=jnp.stack(cov_chol),
            nu_k=jnp.array(nu_k),
            lam_k=jnp.array(lam_k),
            N_k=N_k,
            S_k=S_k,
            n_trans=n_trans,
            n0=n0,
        ),
        Z,
    )


def init_kmeans(X: list[jax.Array], n_topics, prior, random_state=None):
    flat_X, lengths = flatten_repr(X)
    kmeans = KMeans(n_topics, random_state=random_state).fit(flat_X)
    flat_Z = jnp.array(kmeans.labels_)
    Z = unflatten_repr(flat_Z, lengths)
    return init_from_z(X, Z, n_topics, prior)


def init_random(X: list[jax.Array], n_topics, prior, random_state=None):
    flat_X, lengths = flatten_repr(X)
    if random_state is None:
        key = jax.random.key(random.randint(0, 10_000))
    else:
        key = jax.random.key(random_state)
    flat_Z = jax.random.categorical(key, jnp.ones(n_topics), shape=(flat_X.shape[0],))
    return init_from_z(X, unflatten_repr(flat_Z, lengths), n_topics, prior)


def _recompute_cov_chol(i_topic, z, x, prior, lam, N_k):
    cov_0 = prior["cov_0"]
    mu_0 = prior["mu_0"]
    isin_topic = z == i_topic

    def _get_cov():
        sample_mean = jnp.nansum((x.T * isin_topic).T, axis=0) / jnp.nansum(isin_topic)
        mu = (lam * mu_0 + N_k[i_topic] * sample_mean) / lam

        def _sub_cov(carry, val):
            y, indicator = val
            w = sample_mean - y
            carry += indicator * jnp.outer(w, w)
            return carry, None

        cov, _ = jax.lax.scan(_sub_cov, cov_0, xs=(x, isin_topic))
        return cov + lam * N_k[i_topic] / lam * jnp.outer(
            sample_mean - mu, sample_mean - mu
        )

    cov = jax.lax.cond(N_k[i_topic] >= 1, lambda: _get_cov(), lambda: cov_0)
    return jnp.linalg.cholesky(cov)


def _update_components(z, x, idx, i_span, params, prior, c=1):
    """Adds or removes a span from the components.
    If c==1 it adds, if it's -1, it removes
    """
    z_i = z[idx]
    # If c is 1, it adds, if -1 it removes
    N_k = params["N_k"]
    S_k = params["S_k"]
    nu_k = params["nu_k"]
    lam_k = params["lam_k"]
    cov_chol = params["cov_chol"]
    mu_k = params["mu_k"]
    N_k = N_k.at[z_i].add(c)
    S_k = S_k.at[z_i].add(c * x[idx])
    lam_k = lam_k.at[z_i].add(c)
    nu_k = nu_k.at[z_i].add(c)
    # Parameter updates
    # Equation 4 in Gaussian LDA paper
    update_val = (mu_k[z_i] - x[idx]) * jnp.sqrt((lam_k[z_i]) / (lam_k[z_i] - 1))
    cov_chol = cov_chol.at[z_i].set(chol_rank1(cov_chol[z_i], update_val, c))
    # Sometimes this update doesn't work, in those cases we need to calculate this from scratch
    cov_chol = jax.lax.cond(
        jnp.all(jnp.isfinite(cov_chol)),
        lambda: cov_chol,
        lambda: cov_chol.at[z_i].set(
            _recompute_cov_chol(z_i, z, x, prior, lam_k[z_i], N_k)
        ),
    )
    # Equation (2) from paper
    mu_k = mu_k.at[z_i].set((prior["lam_0"] * mu_k[z_i] + S_k[z_i]) / lam_k[z_i])
    return dict(
        mu_k=mu_k,
        cov_chol=cov_chol,
        nu_k=nu_k,
        lam_k=lam_k,
        N_k=N_k,
        S_k=S_k,
        n_trans=params["n_trans"],
        n0=params["n0"],
    )


def _update_markov(z, idx, i_span, params, n_spans, c=1):
    n0 = params["n0"]
    n_trans = params["n_trans"]
    n0 = jax.lax.cond(i_span == 0, lambda: n0.at[z[idx]].add(c), lambda: n0)
    n_trans = jax.lax.cond(
        i_span != 0, lambda: n_trans.at[z[idx - 1], z[idx]].add(c), lambda: n_trans
    )
    n_trans = jax.lax.cond(
        i_span < (n_spans - 1),
        lambda: n_trans.at[z[idx], z[idx + 1]].add(c),
        lambda: n_trans,
    )
    return dict(
        mu_k=params["mu_k"],
        cov_chol=params["cov_chol"],
        nu_k=params["nu_k"],
        lam_k=params["lam_k"],
        N_k=params["N_k"],
        S_k=params["S_k"],
        n_trans=n_trans,
        n0=n0,
    )


def _get_logits(z, x, idx, i_span, params, prior, n_spans):
    logits = jax.lax.cond(
        i_span == 0,
        lambda: dircat_logits(prior["alpha_0"] + params["n0"]),
        lambda: dircat_logits(prior["alpha_0"] + params["n_trans"][z[idx - 1], :]),
    )
    logits = jax.lax.cond(
        i_span < (n_spans - 1),
        lambda: logits
        + dircat_logits(prior["alpha_0"] + params["n_trans"][:, z[idx + 1]]),
        lambda: logits,
    )
    # Adding the components' contribution to logits
    logits = logits + log_comp_posterior_predictive(x[idx], params)
    return logits


def _gibbs_step(key, idx, i_span, x, z, n_spans, params, prior):
    params = _update_components(z, x, idx, i_span, params, prior, c=-1)
    params = _update_markov(z, idx, i_span, params, n_spans, c=-1)
    logits = _get_logits(z, x, idx, i_span, params, prior, n_spans)
    key, subkey = jax.random.split(key)
    new_label = jax.random.categorical(subkey, logits=logits)
    z = z.at[idx].set(new_label)
    params = _update_components(z, x, idx, i_span, params, prior, c=1)
    params = _update_markov(z, idx, i_span, params, n_spans, c=1)
    return params, z


def collapsed_gibbs_sampler(X, n_topics, prior, n_iter, init_method, seed):
    key = jax.random.key(seed)
    random_state = seed
    if init_method == "kmeans":
        params, Z = init_kmeans(X, n_topics, prior, random_state)
    else:
        params, Z = init_random(X, n_topics, prior, random_state)
    x, lengths = flatten_repr(X)
    lengths = jnp.array(lengths)
    n_spans = jnp.repeat(lengths, lengths)
    i_span = jnp.concatenate([jnp.arange(z.shape[0]) for z in Z])
    z, _ = flatten_repr(Z)
    z = jnp.array(z)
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
