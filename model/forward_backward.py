"""Forward-backward algorithm, implementation from Dynamax (https://github.com/probml/dynamax/blob/main/dynamax/hidden_markov_model/inference.py#L86)"""

import jax
import jax.numpy as jnp


def _normalize(u, axis=0, eps=1e-15):
    u = jnp.where(u == 0, 0, jnp.where(u < eps, eps, u))
    c = u.sum(axis=axis)
    c = jnp.where(c == 0, 1, c)
    return u / c, c


def _predict(probs, A):
    return A.T @ probs


def _condition_on(probs, ll):
    ll_max = ll.max()
    new_probs = probs * jnp.exp(ll - ll_max)
    new_probs, norm = _normalize(new_probs)
    log_norm = jnp.log(norm) + ll_max
    return new_probs, log_norm


def forward(
    initial_distribution,
    transition_matrix,
    log_likelihoods,
):
    num_timesteps, num_states = log_likelihoods.shape

    def _step(carry, t):
        """Filtering step."""
        log_normalizer, predicted_probs = carry

        A = transition_matrix
        ll = log_likelihoods[t]

        filtered_probs, log_norm = _condition_on(predicted_probs, ll)
        log_normalizer += log_norm
        predicted_probs_next = _predict(filtered_probs, A)

        return (log_normalizer, predicted_probs_next), (filtered_probs, predicted_probs)

    carry = (0.0, initial_distribution)
    (log_normalizer, _), (filtered_probs, predicted_probs) = jax.lax.scan(
        _step, carry, jnp.arange(num_timesteps)
    )
    return log_normalizer, filtered_probs, predicted_probs


def backward(
    transition_matrix,
    log_likelihoods,
):
    """Run the filter backwards in time. This is the second step of the forward-backward algorithm."""
    num_timesteps, num_states = log_likelihoods.shape

    def _step(carry, t):
        """Backward filtering step."""
        log_normalizer, backward_pred_probs = carry
        A = transition_matrix
        ll = log_likelihoods[t]

        # Condition on emission at time t, being careful not to overflow.
        backward_filt_probs, log_norm = _condition_on(backward_pred_probs, ll)
        # Update the log normalizer.
        log_normalizer += log_norm
        # Predict the next state (going backward in time).
        next_backward_pred_probs = _predict(backward_filt_probs, A.T)
        return (log_normalizer, next_backward_pred_probs), backward_pred_probs

    (log_normalizer, _), backward_pred_probs = jax.lax.scan(
        _step, (0.0, jnp.ones(num_states)), jnp.arange(num_timesteps), reverse=True
    )
    return log_normalizer, backward_pred_probs


def forward_backward_algorithm(
    initial_distribution,
    transition_matrix,
    log_likelihoods,
    compute_trans_probs: bool = True,
):
    r"""Computed the smoothed state probabilities using the two-filter
    smoother, a.k.a. the **forward-backward algorithm**.

    Transition matrix may be either 2D (if transition probabilities are fixed) or 3D
    if the transition probabilities vary over time. Alternatively, the transition
    matrix may be specified via `transition_fn`, which takes in a time index $t$ and
    returns a transition matrix.
    """
    log_normalizer, filtered_probs, predicted_probs = forward(
        initial_distribution, transition_matrix, log_likelihoods
    )
    log_normalizer, backward_pred_probs = filtered_probs, predicted_probs
    _, backward_pred_probs = backward(transition_matrix, log_normalizer)
    # Compute smoothed probabilities
    smoothed_probs = filtered_probs * backward_pred_probs
    norm = smoothed_probs.sum(axis=1, keepdims=True)
    smoothed_probs /= norm
    return smoothed_probs
