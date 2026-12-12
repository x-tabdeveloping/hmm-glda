"""Positive and signed rank-one updates, diagonal updates and their derivatives."""

import jax
import jax.numpy as jnp
from jax import Array, lax
from jax.experimental import hijax
from jax.scipy.linalg import solve_triangular

EPS = jnp.finfo("float32").eps


def _factor(L: Array) -> Array:
    L = jnp.asarray(L)
    if L.ndim != 2 or L.shape[0] != L.shape[1]:
        raise ValueError("L must be a square, unbatched matrix; batch with jax.vmap")
    if L.dtype not in (jnp.float32, jnp.float64):
        raise TypeError("L must have a real float32 or float64 dtype")
    return L


def _vector(x: Array, n: int, L: Array, name: str) -> Array:
    x = jnp.asarray(x)
    if x.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},), got {x.shape}")
    if x.dtype != L.dtype:
        raise TypeError(f"{name} and L must have the same dtype")
    return x


def _blocks(K: Array, C: Array, L: Array) -> tuple[Array, Array]:
    K, C = jnp.asarray(K), jnp.asarray(C)
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError("C must be a square covariance block")
    if K.shape != (L.shape[0], C.shape[0]):
        raise ValueError("K must have shape (n,r) and C must have shape (r,r)")
    if K.dtype != L.dtype or C.dtype != L.dtype:
        raise TypeError("L, K and C must have the same dtype")
    return K, C


def _replacement(start, K, C, L):
    """Check inputs for replacing r consecutive variables."""
    K, C = jnp.asarray(K), jnp.asarray(C)
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError("C must be a square covariance block")
    n, r = L.shape[0], C.shape[0]
    if r > n or K.shape != (n - r, r):
        raise ValueError("K must have shape (n-r,r), with 0 <= r <= n")
    if K.dtype != L.dtype or C.dtype != L.dtype:
        raise TypeError("L, K and C must have the same dtype")
    return _index(start, n - r + 1), K, C


def _scalar(x: Array | float, L: Array, name: str) -> Array:
    # Python scalars follow the factor precision; typed arrays are never cast.
    x = jnp.asarray(x, dtype=L.dtype) if isinstance(x, (float, int)) else jnp.asarray(x)
    if x.weak_type:
        x = x.astype(L.dtype)
    if x.shape != ():
        raise ValueError(f"{name} must be a scalar")
    if x.dtype != L.dtype:
        raise TypeError(f"{name} and L must have the same dtype")
    return x


def _index(index: Array | int, n: int) -> Array:
    if n == 0:
        raise ValueError("cannot index an empty factor")
    if isinstance(index, int) and not 0 <= index < n:
        raise ValueError(f"index must be in [0, {n})")
    index = jnp.asarray(index)
    if index.shape != () or not jnp.issubdtype(index.dtype, jnp.integer):
        raise TypeError("index must be an integer scalar")
    return index


class _TangentMap(hijax.HiPrim):
    def __init__(self, pullback, residuals, tangents, out_aval, pushforward=None):
        self.in_avals = jax.tree.map(jax.typeof, (residuals, tangents))
        self.out_aval = out_aval
        self.params = dict(
            pullback=pullback,
            pushforward=pushforward,
            in_avals=self.in_avals,
            out_aval=out_aval,
        )
        super().__init__()

    def expand(self, residuals, tangents):
        if self.pushforward is not None:
            return self.pushforward(residuals, tangents)
        # Differentiating the linear pullback also handles masks introduced by
        # batching runtime conditionals. Its primal at zero is discarded.
        zero = jnp.zeros(self.out_aval.shape, self.out_aval.dtype)
        _, pushforward = jax.vjp(lambda G: self.pullback(residuals, G), zero)
        return pushforward(tangents)[0]

    def transpose(self, cotangent, residuals, tangent_accums):
        gradients = self.pullback(residuals, hijax.instantiate_zeros(cotangent))

        def accumulate(accumulator, value):
            if isinstance(accumulator, hijax.GradAccum):
                accumulator.accum(value)

        jax.tree.map(accumulate, tangent_accums, gradients)

    def batch(self, axis_data, args, dims):
        # jacfwd also visits shared primal values. Leave them unbatched.
        if all(d is None for d in jax.tree.leaves(dims, is_leaf=lambda x: x is None)):
            return self(*args), None
        residuals, tangents = args
        residual_dims, tangent_dims = dims

        def pullback(residuals, G):
            gradients = jax.vmap(
                self.pullback, in_axes=(residual_dims, 0), axis_size=axis_data.size
            )(residuals, G)
            # A shared tangent is broadcast in the JVP, so its adjoint sums
            # across the batch; mapped tangents retain their original axis.
            return jax.tree.map(
                lambda g, d: jnp.sum(g, axis=0) if d is None else jnp.moveaxis(g, 0, d),
                gradients,
                tangent_dims,
                is_leaf=lambda x: x is None,
            )

        out_aval = self.out_aval.update(shape=(axis_data.size, *self.out_aval.shape))
        pushforward = None
        if self.pushforward is not None:

            def pushforward(residuals, tangents):
                return jax.vmap(
                    self.pushforward,
                    in_axes=(residual_dims, tangent_dims),
                    axis_size=axis_data.size,
                )(residuals, tangents)

        operation = _TangentMap(pullback, residuals, tangents, out_aval, pushforward)
        return operation(residuals, tangents), 0


def tangent_map(pullback, residuals, tangents, output, pushforward=None):
    """Apply the transpose of a linear pullback, retaining its explicit adjoint."""
    return _TangentMap(pullback, residuals, tangents, jax.typeof(output), pushforward)(
        residuals, tangents
    )


def _rank1(L: Array, u: Array, alpha: Array, start: Array | int = 0) -> Array:
    n = L.shape[0]
    if n == 0:
        return L
    rows = jnp.arange(n)

    def column_step(work, inputs):
        j, column = inputs

        def modify(work):
            diagonal = column[j]
            diagonal = jnp.where(diagonal == 0, EPS, diagonal)
            s = work[j] / diagonal
            c = jnp.sqrt(1 + alpha * s * s)
            c = jnp.where(c == 0, EPS, c)
            updated = (column + (alpha * s) * work) / c
            updated = jnp.where(rows > j, updated, 0)
            updated = updated.at[j].set(diagonal * c)
            residual = jnp.where(rows > j, c * work - s * updated, 0)
            return residual, updated

        return lax.cond(j >= start, modify, lambda work: (work, column), work)

    # Only a vector is carried. AD saves O(n^2) scalar data rather than a
    # sequence of n whole matrix carries, which could require O(n^3) storage.
    _, columns = lax.scan(column_step, u, (rows, L.T))
    return columns.T


def chol_rank1(L: Array, u: Array, alpha: Array | float = 1.0) -> Array:
    """Return chol(L @ L.T + alpha * outer(u, u)).

    L has shape (n, n), u has shape (n,), and alpha is a signed scalar.
    The target must be positive definite. Uses a signed rotation recurrence
    with O(n^2) work, without forming the matrix or taking sqrt(abs(alpha)).
    The weight derivative is therefore defined at alpha=0.

    Supports jit, vmap, JVP and reverse-mode AD on the positive-definite domain.
    Use vmap explicitly for batches.
    """
    L = _factor(L)
    u = _vector(u, L.shape[0], L, "u")
    alpha = _scalar(alpha, L, "alpha")
    return _rank1(L, u, alpha)


def chol_diag_update(L: Array, index: Array | int, delta: Array | float) -> Array:
    """Factor L @ L.T + delta * e_index @ e_index.T, preserving ordering.

    delta is an additive, signed change to the matrix diagonal, not to L's
    diagonal. The target must be positive definite. Earlier factor columns
    are unchanged; the recurrence starts at index, though loop shapes and
    packing still depend on the full n. index is a scalar in [0, n).

    Supports jit, vmap, JVP and reverse-mode AD, including delta=0. No
    derivative is defined for index. Only concrete Python indices are checked.
    """
    L = _factor(L)
    index = _index(index, L.shape[0])
    delta = _scalar(delta, L, "delta")
    u = jax.nn.one_hot(index, L.shape[0], dtype=L.dtype)
    return _rank1(L, u, delta, start=index)


@jax.custom_jvp
def _exclusive_prefix(x: Array) -> Array:
    return jnp.concatenate(
        (jnp.zeros_like(x[..., :1]), jnp.cumsum(x, axis=-1)[..., :-1]), axis=-1
    )


def _prefix_transpose(_, cotangent):
    return _exclusive_prefix(cotangent[..., ::-1])[..., ::-1]


def _prefix_forward(_, tangent):
    return _exclusive_prefix(tangent)


@_exclusive_prefix.defjvp
def _prefix_jvp(primals, tangents):
    (x,), (dx,) = primals, tangents
    y = _exclusive_prefix(x)
    # The transpose is another exclusive scan. An explicit rule avoids XLA
    # lowering the differentiated slice/pad as overlapping full-width windows.
    return y, tangent_map(_prefix_transpose, (), dx, y, _prefix_forward)


def _prefix_norm(v: Array) -> Array:
    """Compute sqrt(1 + prefix_sum(v**2)) without squaring large inputs."""

    def combine(a, b):
        scale = jnp.maximum(a, b)
        ratio = jnp.minimum(a, b) / jnp.where(scale == 0, 1, scale)
        return scale * jnp.sqrt(1 + ratio * ratio)

    values = jnp.concatenate((jnp.ones_like(v[:1]), jnp.abs(v)))
    return lax.associative_scan(combine, values)[1:]


@jax.named_call
def _solve(L: Array, u: Array) -> Array:
    return solve_triangular(L, u, lower=True)


@jax.named_call
def _assemble(L: Array, u: Array, v: Array) -> tuple[Array, Array, Array, Array]:
    rho = _prefix_norm(v)
    previous = jnp.concatenate((jnp.ones_like(rho[:1]), rho[:-1]))
    c = previous / rho
    b = (v / rho) / previous
    residual = u[:, None] - _exclusive_prefix(L * v[None, :])
    Y = jnp.tril(L * c[None, :] + residual * b[None, :])
    # Reuse the solve's diagonal residual instead of subtracting it a second time.
    diagonal = jnp.arange(L.shape[0])
    Y = Y.at[diagonal, diagonal].set(jnp.diag(L) / c)
    return Y, rho, c, b


@jax.named_call
def _backward_rhs(
    L: Array, u: Array, v: Array, rho: Array, b: Array, Y: Array, G: Array, *, sign=1
) -> tuple[Array, Array]:
    B = _exclusive_prefix((G * b[None, :])[:, ::-1])[:, ::-1]
    residual = u[:, None] - jnp.cumsum(L * v[None, :], axis=1)
    E = jnp.tril(sign * (residual / rho[None, :]) / rho[None, :], -1)
    return jnp.sum(G * E - Y * B, axis=0), B


@jax.custom_jvp
def _update(L: Array, u: Array) -> Array:
    return _assemble(L, u, _solve(L, u))[0]


def _update_fwd(L: Array, u: Array):
    v = _solve(L, u)
    Y, rho, c, b = _assemble(L, u, v)
    return Y, (L, u, v, rho, c, b, Y)


def _update_bwd(saved, cotangent):
    L, u, v, rho, c, b, Y = saved
    G = jnp.tril(cotangent)
    rhs, B = _backward_rhs(L, u, v, rho, b, Y, G)
    # Reversing and summing the rotation recurrences gives this solve with the
    # UPDATED factor. Differentiating the whitening solve directly instead uses
    # L.T and can lose accuracy even when the updated covariance is well-conditioned.
    z = solve_triangular(Y, rhs, lower=True, trans="T")
    grad_L = jnp.tril(G * c[None, :] - (B + z[:, None]) * v[None, :])
    grad_u = z + jnp.sum(G * b[None, :], axis=1)
    return grad_L, grad_u


def _update_pushforward(saved, tangents):
    L, u, v, rho, c, b, Y = saved
    dL, du = tangents
    dL = jnp.tril(dL)
    # This is the transpose of _update_bwd, with its stable UPDATED-factor solve.
    # A matvec avoids retaining the dense dL*v product merely for a row sum.
    q = solve_triangular(Y, du - dL @ v, lower=True)
    residual = u[:, None] - jnp.cumsum(L * v[None, :], axis=1)
    E = jnp.tril((residual / rho[None, :]) / rho[None, :], -1)
    prefix = _exclusive_prefix(dL * v[None, :] + Y * q[None, :])
    return jnp.tril(dL * c[None, :] + (du[:, None] - prefix) * b[None, :] + E * q)


@_update.defjvp
def _update_jvp(primals, tangents):
    Y, saved = _update_fwd(*primals)
    return Y, tangent_map(_update_bwd, saved, tangents, Y, _update_pushforward)


def chol_rank1_positive(L: Array, u: Array) -> Array:
    """Return chol(L @ L.T + outer(u, u)) with quadratic work and AD storage.

    L has shape (n,n) and u has shape (n,), with a common real float32/float64
    dtype. L must have a positive diagonal. Supports jit, vmap, and first-order
    JVP and VJP rules, including u=0 and empty factors. Use chol_rank1 for
    signed weights and downdates.

    The algorithm rescales intermediate norms to avoid directly squaring
    large values.
    """
    L = _factor(L)
    u = _vector(u, L.shape[0], L, "u")
    return _update(L, u) if L.shape[0] else L
