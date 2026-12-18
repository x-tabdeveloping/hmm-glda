import random

import jax
import jax.numpy as jnp
from sklearn.cluster import KMeans

from .utils import flatten_repr, unflatten_repr


def n_transitions(z, n_topics):
    z = jnp.array(z, dtype="int32")
    n_trans = jnp.zeros((n_topics, n_topics))
    z_from, z_to = z[:-1], z[1:]
    n_trans = n_trans.at[z_from, z_to].add(1)
    return n_trans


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
    for x, z in zip(X, Z):
        if len(z):
            n0 = n0.at[z[0]].add(1)
        for _x, _z in zip(x, z):
    N_k = jax.nn.one_hot(flat_Z, n_topics).sum(axis=0)
    cov_chol = []
    lam_k = []
    nu_k = []
    mu_k = []
    S_k = []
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
        S_k.append(jnp.sum(X_topic, axis=0))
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
