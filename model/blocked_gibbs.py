"""JAX implementation of a blocked Gibbs sampler. Inspired by the Murphy book section 29.4.4.1 page 996."""

from functools import partial

import jax
import jax.numpy as jnp
from jax.lax import lgamma
from jax.scipy.stats import multivariate_normal
from numpyro.distributions import InverseWishartCholesky
from numpyro.distributions.continuous import _batch_mahalanobis, tri_logabsdet
from tqdm import trange

from .collapsed_gibbs import (_recompute_cov_chol, dircat_logits,
                              log_comp_posterior_predictive,
                              model_loglikelihood)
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


def _update_posterior(z, x, idx, i_span, n_spans, params, prior, c=1):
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
        mu_k=mu_k,
        cov_chol=cov_chol,
        nu_k=nu_k,
        lam_k=lam_k,
        N_k=N_k,
        S_k=S_k,
        n_trans=n_trans,
        n0=n0,
    )


def update_posterior(x, z, new_z, i_span, n_spans, params, prior):
    def _update(idx, params):
        params = _update_posterior(
            z, x, idx, i_span[idx], n_spans[idx], params, prior, c=-1
        )
        params = _update_posterior(
            new_z, x, idx, i_span[idx], n_spans[idx], params, prior, c=1
        )
        return params

    def _step(carry, val):
        _params = carry
        _idx = val
        _params = jax.lax.cond(
            new_z[_idx] == z[_idx], lambda: _params, lambda: _update(_idx, _params)
        )
        return _params, None

    params, _ = jax.lax.scan(_step, params, jnp.arange(x.shape[0]))
    return params


def _sample_invw(key, nu, cov_chol):
    return InverseWishartCholesky(concentration=nu, scale_tril=cov_chol).sample(key)


def _sample_mvn(key, mu, cov_chol):
    Z = jax.random.normal(key, shape=mu.shape)
    return mu + cov_chol @ Z


def sample_posterior(key, z, x, i_span, n_spans, params, prior):
    # First we sample from the conditional posterior
    n_topics = params["mu_k"].shape[0]
    key, subkey = jax.random.split(key)
    cov_chol = jax.vmap(_sample_invw)(
        jax.random.split(subkey, n_topics), params["nu_k"], params["cov_chol"]
    )
    key, subkey = jax.random.split(key)
    mu = jax.vmap(_sample_mvn)(
        jax.random.split(subkey, n_topics),
        params["mu_k"],
        1 / params["lam_k"][:, None, None] * cov_chol,
    )
    key, subkey = jax.random.split(key)
    w = jax.random.dirichlet(subkey, prior["alpha_0"] + params["n0"])
    key, subkey = jax.random.split(key)
    A = jax.random.dirichlet(subkey, prior["alpha_0"] + params["n_trans"])
    # Then we sample from Z using the forward-backward algorithm based on these parameters
    emission_loglik = jax.vmap(partial(mn_logprob, x=x))(mu=mu, cov_chol=cov_chol).T
    probs = forward_backward_algorithm(
        initial_distribution=w,
        transition_matrix=A,
        log_likelihoods=emission_loglik,
        i_span=i_span,
        n_spans=n_spans,
    )
    new_z = jnp.argmax(jax.random.multinomial(key, n=1, p=probs), axis=1)
    return new_z


def component_loglikelihood(x, params):
    ll = jax.vmap(partial(log_comp_posterior_predictive, params=params))(x)
    return ll


def _gibbs_step(key, idx, i_span, x, z, n_spans, params, prior):
    key, subkey = jax.random.split(key)
    new_z = sample_posterior(subkey, z, x, i_span, n_spans, params, prior)
    params = update_posterior(x, z, new_z, i_span, n_spans, params, prior)
    return params, new_z, jnp.sum(z != new_z)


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
    idx = jnp.arange(x.shape[0])
    x = jnp.array(x)

    @jax.jit
    def _one_iter(i_iter, val):
        key, params, z = val
        params, z, n_updates = _gibbs_step(
            key, idx, i_span, x, z, n_spans, params, prior
        )
        return key, params, z, n_updates

    pbar = trange(n_iter)
    history = []
    for i_iter in pbar:
        key, params, z, n_updates = jax.block_until_ready(
            _one_iter(i_iter, (key, params, z))
        )
        if n_updates == 0:
            print(f"Converged after {i_iter} iterations, stopping.")
            break
        loglik = float(jnp.sum(model_loglikelihood(x, z, params)))
        pbar.set_description(f"Loglikelihood: {loglik:.2f}, Label changes: {n_updates}")
        history.append(loglik)
    return params, z, history
