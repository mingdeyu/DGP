import math
from decimal import Decimal, localcontext
from llvmlite import ir
from numba import types
from numba.extending import intrinsic
from math import erfc as _m52opt_erfc
from numba import njit, prange, config, set_num_threads
import numpy as np
from math import erf, sqrt, pi, exp, fabs
from numpy.random import randn
from scipy.linalg import pinvh, cholesky, solve_triangular, LinAlgError
from scipy.special import betaln, gammaln
import itertools
from psutil import cpu_count
from functools import lru_cache
from .chol_backend import forward_solve_inplace

core_num = cpu_count(logical = False)
max_threads = config.NUMBA_NUM_THREADS
core_num = min(core_num or max_threads, max_threads)
config.THREADING_LAYER = 'tbb'
set_num_threads(core_num)

SQRT5 = 2.2360679774997898
FIVE_THIRDS = 1.6666666666666667  # 5/3
INV_SQRT2 = 0.7071067811865475
INV_SQRT2PI = 0.3989422804014327  # 1/sqrt(2*pi)

def _mixture_variance(means, variances):
    """Total variance across equally weighted imputations."""
    if len(means) == 1:
        return np.array(variances[0], copy=True)
    centered = np.asarray(means) - means[0]
    return np.mean(variances, axis=0) + np.var(centered, axis=0)


@njit(cache=True, fastmath=False, inline='never')
def _clip_linked_variance(variance):
    return 0.0 if variance <= 0.0 else variance


@njit(cache=True)
def g(coef1, coef2, x, name):
    if name=='ga':
        return np.sum(coef1*np.log(x)-coef2*x)
    else:
        return np.sum(-coef1*np.log(x)-coef2/x)

######functions for imputer########
def fmvn(cov, scale):
    """Generate multivariate Gaussian random samples without means.
    """
    L = cholesky(cov, lower=True, check_finite=False)
    return mvn_from_chol_nb(L, sqrt(float(scale[0])))

@njit(cache=True)
def mvn_from_chol_nb(L, sqrt_scale):
    """Generate multivariate Gaussian random samples without means.
    """
    n = L.shape[0]
    sn = randn(n)
    out = L @ sn
    return sqrt_scale * out

@njit(cache=True)
def update_f(f,nu,theta):
    """Update ESS proposal samples.
    """
    fp=f*np.cos(theta) + nu*np.sin(theta)
    return fp

@njit(cache=True)
def logdet_nb(L):
    return 2*np.sum(np.log(np.abs(np.diag(L))))

######Gauss-Hermite quadrature######
# def ghdiag(fct,mu,var,y):
#     x, w = np.polynomial.hermite.hermgauss(10)
#     N = np.shape(mu)[1]
#     const = np.pi**(-0.5*N)
#     xn = np.array(list(itertools.product(*(x,)*N)))
#     wn = np.prod(np.array(list(itertools.product(*(w,)*N))), 1)[:, None]
#     fn = sqrt(2.0)*(np.sqrt(var[:,None])*xn) + mu[:,None]
#     llik=fct(y[:,None],fn)
#     return np.sum(np.exp(np.log((wn * const)[None,:]) + llik), axis=1)


_GH_WORKSPACE_BYTES = 8 * 1024 * 1024
_GH_GRID_ENTRY_BYTES = 512 * 1024


@lru_cache(maxsize=8)
def _hermgauss_1d(q: int):
    x, w = np.polynomial.hermite.hermgauss(q)
    return np.asarray(x, dtype=np.float64), np.asarray(w, dtype=np.float64)


def _gh_tensor_block(N, q, start, stop):
    """Enumerate a bounded tensor block in itertools.product order."""
    x, w = _hermgauss_1d(q)
    logw1 = np.log(w) - 0.5 * np.log(np.pi)
    index = np.arange(start, stop, dtype=np.int64)
    nodes = np.empty((stop - start, N), dtype=np.float64)
    logw = np.zeros(stop - start, dtype=np.float64)
    for k in range(N - 1, -1, -1):
        digit = index % q
        index //= q
        nodes[:, k] = x[digit]
        logw += logw1[digit]
    return nodes, logw


@lru_cache(maxsize=4)
def _gh_tensor_grid_cached(N, q):
    
    return _gh_tensor_block(N, q, 0, q ** N)


def _gh_tensor_grid(N: int, q: int):
    """Return a tensor grid; cache only small grids, in original node order."""
    _hermgauss_1d(q)
    if N == 0:
        raise ValueError('need at least one array to stack')
    if 8 * (q ** N) * (N + 1) <= _GH_GRID_ENTRY_BYTES:
        return _gh_tensor_grid_cached(N, q)
    return _gh_tensor_block(N, q, 0, q ** N)



_gh_tensor_grid.cache_clear = _gh_tensor_grid_cached.cache_clear
_gh_tensor_grid.cache_info = _gh_tensor_grid_cached.cache_info


def _gh_node_blocks(N, q, block):
    P = q ** N
    if 8 * P * (N + 1) <= _GH_GRID_ENTRY_BYTES:
        nodes, logw = _gh_tensor_grid_cached(N, q)
        for j in range(0, P, block):
            yield nodes[j:j + block], logw[j:j + block]
    else:
        for j in range(0, P, block):
            yield _gh_tensor_block(N, q, j, min(j + block, P))


def _logsumexp_axis1(a: np.ndarray) -> np.ndarray:
    """Stable logsumexp over axis 1, including impossible contributions."""
    if a.shape[1] == 0:
        return np.full(a.shape[0], -np.inf, dtype=np.float64)
    amax = np.max(a, axis=1, keepdims=True)
    
    amax = np.where(np.isfinite(amax), amax, 0.0)
    with np.errstate(under='ignore', over='ignore', divide='ignore', invalid='ignore'):
        shifted = a - amax
        np.exp(shifted, out=shifted)
        return amax[:, 0] + np.log(np.sum(shifted, axis=1))


def _gh_log_values(fct, y, latent):
    values = np.asarray(fct(y[:, None], latent))
    if values.ndim == 3 and values.shape[-1] == 1:
        return values[..., 0]
    if values.ndim != 2:
        raise ValueError(f'Unexpected llik shape {values.shape}; expected (M,B) or (M,B,1).')
    return values


def _gh_integrate_group(fct, mu, var, y, active, q, block):
    """Bound row/node intermediates; callbacks still receive all coordinates."""
    M, N = mu.shape
    D = len(active)
    B = min(block, q ** D)
    width = max(1, min(M, _GH_WORKSPACE_BYTES // (8 * B * (2 * N + 6))))
    total = np.full(M, -np.inf, dtype=np.float64)
    sqrt_var = np.sqrt(var)
    sqrt2 = np.sqrt(2.0)
    deterministic = np.ones(N, dtype=bool)
    deterministic[active] = False
    fixed = np.flatnonzero(deterministic)
    for nodes, logw in _gh_node_blocks(D, q, block):
        for first in range(0, M, width):
            last = min(first + width, M)
            latent = np.empty((last - first, len(nodes), N), dtype=np.float64)
            for k in fixed:
                latent[:, :, k] = mu[first:last, k, None]
            for j, k in enumerate(active):
                np.multiply(sqrt_var[first:last, k, None], nodes[None, :, j], out=latent[:, :, k])
                latent[:, :, k] *= sqrt2
                latent[:, :, k] += mu[first:last, k, None]
            values = _gh_log_values(fct, y[first:last], latent)
            total[first:last] = np.logaddexp(total[first:last], _logsumexp_axis1(values + logw))
    return total


def _ghdiag_log(fct, mu, var, y, q: int = 10, block: int = 8192, max_nodes: int = 2_000_000):
    """Log of diagonal Gaussian GH integral; pointwise likelihood callbacks."""
    mu = np.asarray(mu, dtype=np.float64)
    var = np.asarray(var, dtype=np.float64)
    y = np.asarray(y)
    M, N = mu.shape
    P = q ** N
    
    if P > max_nodes:
        raise ValueError(
            f'Tensor GH grid too large: q**N = {q}^{N} = {P} nodes. '
            'Increase max_nodes, reduce N/q, or switch to a different approximation.'
        )
    _hermgauss_1d(q)  
    if N == 0:
        raise ValueError('need at least one array to stack')
    node_range = range(0, P, block)  
    if not node_range or M == 0:
        return np.full(M, -np.inf, dtype=np.float64)
    if var.ndim < 2:
        var[:, None, :]  
    if var.shape != mu.shape:
        var = np.broadcast_to(var, mu.shape)
    if y.shape[0] == 1 and M != 1:
        y = np.broadcast_to(y, (M,) + y.shape[1:])

    zero = var == 0.0
    if zero.any():
        if zero.all():
            if 8 * M * (2 * N + 6) > _GH_WORKSPACE_BYTES:
                return _gh_integrate_group(fct, mu, var, y, np.empty(0, dtype=int), q, block)
            values = _logsumexp_axis1(_gh_log_values(fct, y, mu[:, None, :].copy()))
            return np.broadcast_to(values, (M,)).copy()
        total = np.full(M, -np.inf, dtype=np.float64)
        masks, groups = np.unique(zero, axis=0, return_inverse=True)
        for i, fixed in enumerate(masks):
            rows = np.flatnonzero(groups == i)
            means, variances, observations = mu[rows], var[rows], y[rows]
            active = np.flatnonzero(~fixed)
            if len(active) == 0 and 8 * len(rows) * (2 * N + 6) <= _GH_WORKSPACE_BYTES:
                total[rows] = _logsumexp_axis1(_gh_log_values(fct, observations, means[:, None, :].copy()))
            else:
                total[rows] = _gh_integrate_group(fct, means, variances, observations, active, q, block)
        return total

    estimate = 8 * M * min(P, block) * (2 * N + 6)
    if estimate > _GH_WORKSPACE_BYTES:
        return _gh_integrate_group(fct, mu, var, y, np.arange(N), q, block)

    
    sqrt_var = np.sqrt(var)
    sqrt2 = np.sqrt(2.0)
    if P <= block and 8 * P * (N + 1) <= _GH_GRID_ENTRY_BYTES:
        nodes, logw = _gh_tensor_grid_cached(N, q)
        latent = sqrt2 * (sqrt_var[:, None, :] * nodes[None, :, :]) + mu[:, None, :]
        values = _logsumexp_axis1(_gh_log_values(fct, y, latent) + logw)
        return values if values.shape == (M,) else np.broadcast_to(values, (M,)).copy()
    total = np.full(M, -np.inf, dtype=np.float64)
    for nodes, logw in _gh_node_blocks(N, q, block):
        latent = sqrt2 * (sqrt_var[:, None, :] * nodes[None, :, :]) + mu[:, None, :]
        log_block = _logsumexp_axis1(_gh_log_values(fct, y, latent) + logw)
        total = np.logaddexp(total, log_block)
    return total


######MICE smooth pred var calculation######
def mice_var(x, x_extra, input_dim, connect, name, length, scale, nugget, nugget_s):
    """Calculate latent predictive variances with smoothed candidate-set conditioning.
    """
    kernel_input=x[:,input_dim]
    if connect is not None:
        kernel_global_input=x_extra[:,connect]
        kernel_input=np.concatenate((kernel_input, kernel_global_input),1)
    kernel_nugget=max(nugget_s,nugget)
    R=K_matrix_nb(kernel_input, length, kernel_nugget, name)
    n = R.shape[0]
    try:
        L = cholesky(R, lower=True, check_finite=False)
        invL = solve_triangular(L, np.eye(n), lower=True, check_finite=False)
        diag_Rinv = np.sum(invL * invL, axis=0)
        sigma2 = (scale / diag_Rinv).reshape(-1, 1)
    except LinAlgError:
        Rinv=pinvh(R,check_finite=False)
        sigma2 = (scale/np.diag(Rinv)).reshape(-1,1)
    sigma2 -= scale * kernel_nugget
    if not np.all(sigma2 > 0):
        raise ValueError('MICE latent denominator must be positive')
    return sigma2

######helper functions for predictions########
@njit(cache=True, fastmath=True)
def cond_mean_core(X, Z, Rinv_y, length, name):
    n_pred, d = Z.shape
    X_l = X / length         
    out = np.empty(n_pred, dtype=np.float64)
    z_l = np.empty(d, dtype=np.float64)
    
    for t in range(n_pred):
        z_l[:] = Z[t] / length  
        kvec = K_vec_nb(X_l, z_l, name)
        out[t] = np.dot(Rinv_y, kvec)

    return out

def cond_mean(x, z, w1, global_w1, Rinv_y, length, name):
    """Make GP predictions."""
    if z is not None:
        x = np.concatenate((x, z), axis=1)
        w1 = np.concatenate((w1, global_w1), axis=1)

    x = np.ascontiguousarray(x, dtype=np.float64)
    w1 = np.ascontiguousarray(w1, dtype=np.float64)

    return cond_mean_core(w1, x, Rinv_y, length, name)

@njit(cache=True)
def K_matrix_nb(xi, length, nugget, name, parallel = False):
    nugget = np.atleast_1d(np.asarray(nugget, dtype=np.float64))
    if name == "sexp":
        if parallel:
            return K_sexp_nb_parallel(xi, length, nugget)
        else:
            return K_sexp_nb(xi, length, nugget)
    else:
        if parallel:
            return K_matern25_nb_parallel(xi, length, nugget)
        else:
            return K_matern25_nb(xi, length, nugget)
        
@njit(cache=True)
def K_sexp_nb(xi, length, nugget):
    n, d = xi.shape
    iso = (length.size == 1)

    K = np.empty((n, n), dtype=np.float64)
    nug_scalar = (nugget.size == 1)

    if nug_scalar:
        ng0 = nugget[0]
        for i in range(n):
            K[i, i] = 1.0 + ng0
    else:
        for i in range(n):
            K[i, i] = 1.0 + nugget[i]

    if iso:
        inv = 1.0 / length[0]
        for i in range(1, n):
            xi_i = xi[i]
            for j in range(i):
                xi_j = xi[j]
                dist = 0.0
                for k in range(d):
                    diff = (xi_i[k] - xi_j[k]) * inv
                    dist += diff * diff
                kij = exp(-dist)
                K[i, j] = kij
                K[j, i] = kij
    else:
        inv_ell = np.empty(d, dtype=np.float64)
        for k in range(d):
            inv_ell[k] = 1.0 / length[k]

        for i in range(1, n):
            xi_i = xi[i]
            for j in range(i):
                xi_j = xi[j]
                dist = 0.0
                for k in range(d):
                    diff = (xi_i[k] - xi_j[k]) * inv_ell[k]
                    t = diff * diff
                    dist += t
                kij = exp(-dist)
                K[i, j] = kij
                K[j, i] = kij
    return K


@njit(cache=True, fastmath=False, inline='never')
def K_matern25_nb(xi, length, nugget):
    n, d = xi.shape
    iso = length.size == 1
    K = np.empty((n, n), dtype=np.float64)
    nug_scalar = nugget.size == 1
    if nug_scalar:
        ng0 = nugget[0]
        for i in range(n):
            K[i, i] = 1.0 + ng0
    else:
        for i in range(n):
            K[i, i] = 1.0 + nugget[i]
    if iso:
        inv = 1.0 / length[0]
        for i in range(1, n):
            for j in range(i):
                coef1 = 1.0
                coef2 = 0.0
                for k in range(d):
                    distk = fabs((xi[i, k] - xi[j, k]) * inv)
                    el1 = 1.0 + SQRT5 * distk
                    el2 = FIVE_THIRDS * distk * distk
                    coef = el1 + el2
                    coef1 *= coef
                    coef2 += distk
                if coef2 <= 300.0 and coef1 <= 1e+300:
                    kij = coef1 * exp(-SQRT5 * coef2)
                else:
                    kij = _m5_log_pair(xi[i], xi[j], length, 2)
                K[i, j] = kij
                K[j, i] = kij
    else:
        inv_ell = np.empty(d, dtype=np.float64)
        for k in range(d):
            inv_ell[k] = 1.0 / length[k]
        for i in range(1, n):
            for j in range(i):
                coef1 = 1.0
                coef2 = 0.0
                for k in range(d):
                    distk = fabs((xi[i, k] - xi[j, k]) * inv_ell[k])
                    el1 = 1.0 + SQRT5 * distk
                    el2 = FIVE_THIRDS * distk * distk
                    coef = el1 + el2
                    coef1 *= coef
                    coef2 += distk
                if coef2 <= 300.0 and coef1 <= 1e+300:
                    kij = coef1 * exp(-SQRT5 * coef2)
                else:
                    kij = _m5_log_pair(xi[i], xi[j], length, 2)
                K[i, j] = kij
                K[j, i] = kij
    return K

@njit(cache=True, parallel=True)
def K_sexp_nb_parallel(xi, length, nugget):
    n, d = xi.shape
    iso = (length.size == 1)

    K = np.empty((n, n), dtype=np.float64)
    nug_scalar = (nugget.size == 1)

    if nug_scalar:
        ng0 = nugget[0]
        for i in range(n):
            K[i, i] = 1.0 + ng0
    else:
        for i in range(n):
            K[i, i] = 1.0 + nugget[i]

    if iso:
        inv = 1.0 / length[0]
        for task in prange(n // 2):
            low = np.int64(task) + 1
            high = n - low
            for side in range(1 if low == high else 2):
                i = low if side == 0 else high
                xi_i = xi[i]
                for j in range(i):
                    xi_j = xi[j]
                    dist = 0.0
                    for k in range(d):
                        diff = (xi_i[k] - xi_j[k]) * inv
                        dist += diff * diff
                    kij = exp(-dist)
                    K[i, j] = kij
                    K[j, i] = kij
    else:
        inv_ell = np.empty(d, dtype=np.float64)
        for k in range(d):
            inv_ell[k] = 1.0 / length[k]

        for task in prange(n // 2):
            low = np.int64(task) + 1
            high = n - low
            for side in range(1 if low == high else 2):
                i = low if side == 0 else high
                xi_i = xi[i]
                for j in range(i):
                    xi_j = xi[j]
                    dist = 0.0
                    for k in range(d):
                        diff = (xi_i[k] - xi_j[k]) * inv_ell[k]
                        t = diff * diff
                        dist += t
                    kij = exp(-dist)
                    K[i, j] = kij
                    K[j, i] = kij
    return K


@njit(cache=True, fastmath=False, inline='never', parallel=True)
def K_matern25_nb_parallel(xi, length, nugget):
    n, d = xi.shape
    iso = length.size == 1
    K = np.empty((n, n), dtype=np.float64)
    nug_scalar = nugget.size == 1
    if nug_scalar:
        ng0 = nugget[0]
        for i in range(n):
            K[i, i] = 1.0 + ng0
    else:
        for i in range(n):
            K[i, i] = 1.0 + nugget[i]
    if iso:
        inv = 1.0 / length[0]
        for task in prange(n // 2):
            low = np.int64(task) + 1
            high = n - low
            for side in range(1 if low == high else 2):
                i = low if side == 0 else high
                for j in range(i):
                    coef1 = 1.0
                    coef2 = 0.0
                    for k in range(d):
                        distk = fabs((xi[i, k] - xi[j, k]) * inv)
                        el1 = 1.0 + SQRT5 * distk
                        el2 = FIVE_THIRDS * distk * distk
                        coef = el1 + el2
                        coef1 *= coef
                        coef2 += distk
                    if coef2 <= 300.0 and coef1 <= 1e+300:
                        kij = coef1 * exp(-SQRT5 * coef2)
                    else:
                        kij = _m5_log_pair(xi[i], xi[j], length, 2)
                    K[i, j] = kij
                    K[j, i] = kij
    else:
        inv_ell = np.empty(d, dtype=np.float64)
        for k in range(d):
            inv_ell[k] = 1.0 / length[k]
        for task in prange(n // 2):
            low = np.int64(task) + 1
            high = n - low
            for side in range(1 if low == high else 2):
                i = low if side == 0 else high
                for j in range(i):
                    coef1 = 1.0
                    coef2 = 0.0
                    for k in range(d):
                        distk = fabs((xi[i, k] - xi[j, k]) * inv_ell[k])
                        el1 = 1.0 + SQRT5 * distk
                        el2 = FIVE_THIRDS * distk * distk
                        coef = el1 + el2
                        coef1 *= coef
                        coef2 += distk
                    if coef2 <= 300.0 and coef1 <= 1e+300:
                        kij = coef1 * exp(-SQRT5 * coef2)
                    else:
                        kij = _m5_log_pair(xi[i], xi[j], length, 2)
                    K[i, j] = kij
                    K[j, i] = kij
    return K

@njit(cache=True)
def K_vec_nb(X, z, name):
    """Compute cross-correlation vector between training inputs X and a single test point z."""
    if name == "sexp":                                           
        return K_vec_sexp_nb(X, z)                      
    else:
        return K_vec_matern25_nb(X, z)                


@njit(cache=True, fastmath=True)
def K_vec_sexp_nb(X, z):
    n1, d = X.shape                                  
    K_vec = np.empty(n1, dtype=np.float64)   
    for i in range(n1):
        Xi = X[i]
        dist = 0.0
        for k in range(d):
            diff = Xi[k] - z[k]                  
            dist += diff * diff
        K_vec[i] = exp(-dist)
    return K_vec                    


@njit(cache=True, fastmath={'reassoc', 'contract'}, inline='never')
def K_vec_matern25_nb(X, z):
    n1, d = X.shape
    K_vec = np.empty(n1, dtype=np.float64)
    for i in range(n1):
        coef1 = 1.0
        coef2 = 0.0
        for k in range(d):
            distk = fabs(X[i, k] - z[k])
            coef1 *= 1.0 + SQRT5 * distk + FIVE_THIRDS * distk * distk
            coef2 += distk
        if coef2 <= 300.0 and coef1 <= 1e+300:
            K_vec[i] = coef1 * exp(-SQRT5 * coef2)
        else:
            K_vec[i] = _m5_log_pair(X[i], z, z, 0)
    return K_vec

# gp predictions (non-vecchia)

@njit(cache=True, fastmath=False, inline='never')
def _gp_chol_variance(L, r, nugget):
    forward_solve_inplace(L, r, len(r))
    return (1.0 - np.dot(r, r)) + nugget


@njit(cache=True)
def gp_non_parallel(x,w1,Rinv,Rinv_y,scale,nugget,name,Rchol=None):
    """Make GP predictions
    """
    n_pred = x.shape[0]
    m, v = np.empty(n_pred), np.empty(n_pred)
    for i in range(n_pred):
        ri=K_vec_nb(w1,x[i],name)
        m[i] = np.dot(Rinv_y, ri)
        if Rchol is None:
            Rinv_ri=np.dot(Rinv,ri)
            r_Rinv_r=np.dot(ri, Rinv_ri)
            variance = (1.0 - r_Rinv_r) + nugget
        else:
            variance = _gp_chol_variance(Rchol, ri, nugget)
        v[i] = scale * max(variance, 0.0)
    return m, v


@njit(cache=True)
def gp(x,w1,Rinv,Rinv_y,scale,nugget,name,Rchol=None):
    """Make GP predictions with contiguous rows for the symmetric inverse."""
    if Rinv.flags.f_contiguous and not Rinv.flags.c_contiguous:
        return _gp_layout_core(x,w1,Rinv.T,Rinv_y,scale,nugget,name,Rchol)
    return _gp_layout_core(x,w1,Rinv,Rinv_y,scale,nugget,name,Rchol)


@njit(cache=True, parallel=True)
def _gp_layout_core(x,w1,Rinv,Rinv_y,scale,nugget,name,Rchol=None):
    """Make GP predictions
    """
    n_pred = x.shape[0]
    n_train = w1.shape[0]
    m, v = np.empty(n_pred), np.empty(n_pred)
    for i in prange(n_pred):
        ri=K_vec_nb(w1,x[i],name)
        m[i] = np.dot(Rinv_y, ri)
        if Rchol is None:
            r_Rinv_r=quad0(Rinv, ri, n_train)
            variance = (1.0 - r_Rinv_r) + nugget
        else:
            variance = _gp_chol_variance(Rchol, ri, nugget)
        v[i] = scale * max(variance, 0.0)
    return m, v

@njit(cache=True, fastmath=True)
def quad0(A, B, n):
    s = 0.0
    for k in range(n):
        bk = B[k]
        s += A[k, k] * bk * bk
        for l in range(k):
            s += 2.0 * A[k, l] * bk * B[l]
    return s

# linked GP predictions (non-vecchia, sexp)




@njit(cache=True)
def _seopt_workspace(n,d):
    return np.empty(n),np.empty(n),np.empty((d,n)),np.empty((min(32,n),n))


@njit(cache=True,fastmath=True)
def _seopt_prepare(w1,m_row,v_row,inv_len,I,B,E,validate=True):
    """I_i and sqrt(J_ii); J_ij=B_i*B_j*exp(-||E_i-E_j||^2).

    E only contains positive-variance coordinates. All deterministic dimensions
    are absorbed in the endpoint factors. Coordinates are centered before scaling.
    """
    n,d=w1.shape
    if validate and (len(m_row)!=d or len(v_row)!=d or len(inv_len)!=d):
        raise ValueError('Mean, variance and inverse length must have d entries')
    for i in range(n):I[i]=0.0;B[i]=0.0
    ic=1.0;bc=1.0;active=0
    for k in range(d):
        inv=inv_len[k]
        if validate and (v_row[k]<0.0 or inv<=0.0):
            raise ValueError('Require variance>=0 and inverse length>0')
        q=v_row[k]*inv*inv
        di=1.0/(1.0+2.0*q)
        dj=1.0/(1.0+4.0*q)
        ic*=sqrt(di)
        bc*=sqrt(sqrt(dj))
        for i in range(n):
            r=(w1[i,k]-m_row[k])*inv
            rr=r*r
            I[i]+=rr*di
            B[i]+=rr*dj
        if v_row[k]!=0.0:
            c=sqrt(2.0*q*dj)*inv
            anchor=0.0
            if n:
                lo=w1[0,k];hi=w1[0,k]
                for i in range(1,n):lo=min(lo,w1[i,k]);hi=max(hi,w1[i,k])
                anchor=0.5*lo+0.5*hi
            for i in range(n):E[active,i]=(w1[i,k]-anchor)*c
            active+=1
    for i in range(n):I[i]=ic*exp(-I[i]);B[i]=bc*exp(-B[i])
    return active


@njit(cache=True,fastmath=True)
def _seopt_contract(I,B,E,tile,active,Rinv,Rinv_y):
    n=len(I);IR=0.0;quad=0.0;tr=0.0
    for i in range(n):
        IR+=I[i]*Rinv_y[i]
        diagonal=B[i]*B[i]
        tr+=Rinv[i,i]*diagonal
        quad+=diagonal*Rinv_y[i]*Rinv_y[i]
    if active==0:
        for i in range(n):
            for j in range(i):tr+=2.0*Rinv[i,j]*I[i]*I[j]
        return IR,IR*IR,tr
    if active==1:
        for i in range(n):
            for j in range(i):
                delta=E[0,i]-E[0,j]
                Jij=B[i]*B[j]*exp(-delta*delta)
                tr+=2.0*Rinv[i,j]*Jij
                quad+=2.0*Jij*Rinv_y[i]*Rinv_y[j]
        return IR,quad,tr
    if n==0:return IR,quad,tr
    for ib in range(0,n,tile.shape[0]):
        ie=min(n,ib+tile.shape[0])
        for i in range(ib,ie):
            for j in range(i):tile[i-ib,j]=0.0
        for k in range(active):
            for i in range(ib,ie):
                for j in range(i):
                    delta=E[k,i]-E[k,j]
                    tile[i-ib,j]+=delta*delta
        for i in range(ib,ie):
            for j in range(i):
                Jij=B[i]*B[j]*exp(-tile[i-ib,j])
                tr+=2.0*Rinv[i,j]*Jij
                quad+=2.0*Jij*Rinv_y[i]*Rinv_y[j]
    return IR,quad,tr


@njit(cache=True)
def _seopt_query(m_row,v_row,w1,Rinv,Rinv_y,inv_len_w,workspace):
    I,B,E,tile=workspace
    active=_seopt_prepare(w1,m_row,v_row,inv_len_w,I,B,E)
    return _seopt_contract(I,B,E,tile,active,Rinv,Rinv_y)


@njit(cache=True)
def _seopt_query_withz(m_row,v_row,z_row,w1,global_w1,Rinv,Rinv_y,inv_len_w,inv_len_z,workspace):
    I,B,E,tile=workspace
    active=_seopt_prepare(w1,m_row,v_row,inv_len_w,I,B,E)
    zi=_sexp_kvec_invlen(global_w1,z_row,inv_len_z)
    for i in range(len(I)):I[i]*=zi[i];B[i]*=zi[i]
    return _seopt_contract(I,B,E,tile,active,Rinv,Rinv_y)


@njit(cache=True, fastmath=True, inline="always")
def _sexp_kvec_invlen(X, z, inv_len):
    """Compute exp(-|| (X-z)/length ||^2) using inv_len; returns (n,)"""
    n, d = X.shape
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        dist = 0.0
        for k in range(d):
            diff = (X[i, k] - z[k]) * inv_len[k]
            dist += diff * diff
        out[i] = exp(-dist)
    return out

@njit(cache=True,fastmath=True)
def link_gp_sexp_noz_serial(m, v, w1, Rinv, Rinv_y, scale, inv_len_w, nugget):
    p,d=m.shape
    means=np.empty(p);variances=np.empty(p)
    ws=_seopt_workspace(len(w1),d)
    for t in range(p):
        IR,quad,tr=_seopt_query(m[t],v[t],w1,Rinv,Rinv_y,inv_len_w,ws)
        means[t]=IR;variances[t]=_clip_linked_variance(quad-IR*IR+scale*(1.0-tr)+scale*nugget)
    return means,variances




@njit(cache=True,fastmath=True,parallel=True)
def link_gp_sexp_noz_parallel(m, v, w1, Rinv, Rinv_y, scale, inv_len_w, nugget):
    p,d=m.shape
    means=np.empty(p);variances=np.empty(p)
    for t in prange(p):
        ws=_seopt_workspace(len(w1),d)
        IR,quad,tr=_seopt_query(m[t],v[t],w1,Rinv,Rinv_y,inv_len_w,ws)
        means[t]=IR;variances[t]=_clip_linked_variance(quad-IR*IR+scale*(1.0-tr)+scale*nugget)
    return means,variances



@njit(cache=True,fastmath=True)
def link_gp_sexp_withz_serial(m, v, z, w1, global_w1, Rinv, Rinv_y, scale, inv_len_w, inv_len_z, nugget):
    p,d=m.shape
    means=np.empty(p);variances=np.empty(p)
    ws=_seopt_workspace(len(w1),d)
    for t in range(p):
        IR,quad,tr=_seopt_query_withz(m[t],v[t],z[t],w1,global_w1,Rinv,Rinv_y,inv_len_w,inv_len_z,ws)
        means[t]=IR;variances[t]=_clip_linked_variance(quad-IR*IR+scale*(1.0-tr)+scale*nugget)
    return means,variances



@njit(cache=True,fastmath=True,parallel=True)
def link_gp_sexp_withz_parallel(m, v, z, w1, global_w1, Rinv, Rinv_y, scale, inv_len_w, inv_len_z, nugget):
    p,d=m.shape
    means=np.empty(p);variances=np.empty(p)
    for t in prange(p):
        ws=_seopt_workspace(len(w1),d)
        IR,quad,tr=_seopt_query_withz(m[t],v[t],z[t],w1,global_w1,Rinv,Rinv_y,inv_len_w,inv_len_z,ws)
        means[t]=IR;variances[t]=_clip_linked_variance(quad-IR*IR+scale*(1.0-tr)+scale*nugget)
    return means,variances


# linked GP predictions (non-vecchia, matern2.5)

@njit(cache=True, fastmath=False, inline='never')
def _matern25_det_1d(absdiff_scaled):
    r = absdiff_scaled
    if r <= 300.0:
        return (1.0 + SQRT5 * r + FIVE_THIRDS * r * r) * exp(-SQRT5 * r)
    return exp(-_m5_cost(SQRT5 * r))



@njit(cache=True, fastmath={'reassoc', 'contract'}, inline='never')
def _matern25_kvec_invlen(X, z, inv_len):
    """
    Deterministic Matérn-2.5 kvec (used for global z part, SAME role as K_vec_nb),
    but uses inv_len to avoid divides.
    """
    n, d = X.shape
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        coef1 = 1.0
        coef2 = 0.0
        for k in range(d):
            distk = abs((X[i, k] - z[k]) * inv_len[k])
            coef1 *= 1.0 + SQRT5 * distk + FIVE_THIRDS * distk * distk
            coef2 += distk
        if coef2 <= 300.0 and coef1 <= 1e+300:
            out[i] = coef1 * exp(-SQRT5 * coef2)
        else:
            out[i] = _m5_log_pair(X[i], z, inv_len, 1)
    return out



@njit(cache=True, fastmath=False)
def _m52candidate_cf(r,s,ss,density,c):
    """Positive convergents; adjacent truncations bracket the exact R4.

    R4=4/(b+5/(b+6/(...))). Positive continuants avoid subtractive
    forward moment recurrences. The determinant gives the bracket width
    without subtracting convergents. Ratios R1..R3 are then positive.
    Work is capped at the existing maximum depth, with explicit failure.
    """
    b=-(r-c*ss)/s
    lower4=4.0/(b+5.0/b)
    if b>=1.0e9:
        
        
        r4=4.0/b
    else:
        pold=0.0;pcur=4.0;qold=1.0;qcur=b;det=4.0
        converged=False
        for depth in range(5,193):
            pnew=b*pcur+depth*pold
            qnew=b*qcur+depth*qold
            det*=depth
            pold=pcur;pcur=pnew;qold=qcur;qcur=qnew
            if depth%4==0:
                width=det/qcur/qold
                
                
                
                if 20.0*width<=2.0e-15*lower4:
                    converged=True
                    break
                if qcur>1.0e70:
                    pold*=1.0e-70;pcur*=1.0e-70
                    qold*=1.0e-70;qcur*=1.0e-70;det*=1.0e-140
        if not converged:
            raise ValueError('Matérn positive tail fraction did not converge')
        r4=pcur/qcur
    r3=3.0/(b+r4);r2=2.0/(b+r3);r1=1.0/(b+r2)
    f0=density/(b+r1)
    f1=f0*(s*r1);f2=f1*(s*r2);f3=f2*(s*r3);f4=f3*(s*r4)
    if not (np.isfinite(f0) and np.isfinite(f1) and np.isfinite(f2)
            and np.isfinite(f3) and np.isfinite(f4)):
        raise ValueError('Matérn positive tail moments are not finite')
    return f0,f1,f2,f3,f4
















@njit(cache=True,fastmath=False,inline='always')
def _m52opt_tilted(r,s,ss,density,c):
    """Tilted positive-half-line moments, evaluated without saturated 1+erf.

    For wide, left-shifted tails use the positive Laplace continued fraction
    H_n/H_(n-1)=n/(b+H_(n+1)/H_n). This avoids forward cancellation. It evaluates
    the same analytic moments; no input distribution/kernel approximation.
    """
    u=r-c*ss
    if u < -2.0*s and ss>0.25:
        return _m52candidate_cf(r,s,ss,density,c)
    
    
    if u<0.0 and density==0.0:return 0.0,0.0,0.0,0.0,0.0
    f0=exp(0.5*c*c*ss-c*r)*0.5*_m52opt_erfc(-u/(sqrt(2.0)*s))
    f1=u*f0+s*density
    f2=u*f1+ss*f0
    f3=u*f2+2.0*ss*f1
    f4=u*f3+3.0*ss*f2
    return f0,f1,f2,f3,f4


@njit(cache=True,fastmath=True,inline='always')
def _m52opt_tail(r,s,ss,density):
    return _m52opt_tilted(r,s,ss,density,2.0)



@njit(cache=True,inline='always')
def _m52opt_xi(r,s,ss,density):
    p0,p1,p2,p3,p4=_m52opt_tilted(r,s,ss,density,1.0)
    m0,m1,m2,m3,m4=_m52opt_tilted(-r,s,ss,density,1.0)
    return p0+m0+p1+m1+(p2+m2)/3.0



@njit(cache=True, fastmath=False)
def _m52opt_prepare(X, mean, variance, length, I, C, S, D, diag, factor_exponentials, validate=True):
    n, d = X.shape
    if validate:
        if len(mean) != d or len(variance) != d or len(length) != d:
            raise ValueError('mean, variance and length must have d entries')
        for k in range(d):
            if variance[k] < 0.0 or length[k] <= 0.0:
                raise ValueError('Require variance>=0 and length>0')
    for i in range(n):
        I[i] = 1.0
        D[i] = 1.0
        diag[i] = 1.0
    active = 0
    for k in range(d):
        lam = sqrt(5.0) / length[k]
        if variance[k] == 0.0:
            for i in range(n):
                value = _matern25_det_1d(abs(mean[k] - X[i,k]) / length[k])
                I[i] *= value
                D[i] *= value
            continue
        ss = lam * lam * variance[k]
        s = sqrt(ss)
        if n:
            xmin = X[0, k]
            xmax = X[0, k]
            for i in range(1, n):
                xmin = min(xmin, X[i, k])
                xmax = max(xmax, X[i, k])
            span = lam * (xmax - xmin)
            anchor = 0.5 * xmin + 0.5 * xmax
        else:
            span = 0.0
            anchor = 0.0
        factor = factor_exponentials and np.isfinite(span) and (span <= 600.0)
        S[active, 0] = s
        S[active, 1] = ss
        S[active, 2] = 1.0 if factor else 0.0
        S[active, 3] = 3.0 + ss
        S[active, 4] = 9.0 - 3.0 * ss
        S[active, 5] = 6.0 * ss - 3.0
        S[active, 6] = 9.0 - 3.0 * ss + 3.0 * ss * ss
        S[active, 7] = 4.0 * ss
        for i in range(n):
            geometry = lam * (X[i, k] - anchor)
            r = lam * (mean[k] - X[i, k])
            density = exp(-0.5 * r * r / ss) / sqrt(2.0 * pi)
            fp0, fp1, fp2, fp3, fp4 = _m52opt_tail(r, s, ss, density)
            fm0, fm1, fm2, fm3, fm4 = _m52opt_tail(-r, s, ss, density)
            C[active, 0, i] = geometry
            C[active, 1, i] = r
            C[active, 2, i] = 0.5 * erf(-r / (sqrt(2.0) * s))
            C[active, 3, i] = density
            C[active, 4, i] = fp0
            C[active, 5, i] = fp1
            C[active, 6, i] = fp2
            C[active, 7, i] = fp3
            C[active, 8, i] = fp4
            C[active, 9, i] = fm0
            C[active, 10, i] = fm1
            C[active, 11, i] = fm2
            C[active, 12, i] = fm3
            C[active, 13, i] = fm4
            if factor:
                C[active, 14, i] = exp(geometry)
                C[active, 15, i] = exp(-geometry)
            I[i] *= _m52opt_xi(r, s, ss, density)
            diag[i] *= fp0 + fm0 + 2.0 * (fp1 + fm1) + 5.0 / 3.0 * (fp2 + fm2) + 2.0 / 3.0 * (fp3 + fm3) + (fp4 + fm4) / 9.0
        active += 1
    for i in range(n):
        diag[i] *= D[i] * D[i]
    return active


@njit(cache=True, fastmath=True)
def _m52opt_compress(C, S, active):
    """Q_d=A+d*B+d^2*C; precombine its coefficients once per endpoint.

    Store P=s*phi(r/s) and r*P for the factored middle boundary terms.
    """
    for i in range(C.shape[2]):
        for k in range(active):
            for offset in (4, 9):
                f0 = C[k, offset, i]
                f1 = C[k, offset + 1, i]
                f2 = C[k, offset + 2, i]
                f3 = C[k, offset + 3, i]
                f4 = C[k, offset + 4, i]
                C[k, offset, i] = f0 + 2.0 * f1 + 5.0 / 3.0 * f2 + 2.0 / 3.0 * f3 + f4 / 9.0
                C[k, offset + 1, i] = f0 + 5.0 / 3.0 * f1 + f2 + 2.0 / 9.0 * f3
                C[k, offset + 2, i] = (f0 + f1) / 3.0 + f2 / 9.0
            C[k, 3, i] *= S[k, 0]
            C[k, 7, i] = C[k, 1, i] * C[k, 3, i]


@njit(cache=True, fastmath=True, inline='always')
def _m52opt_pair_compressed(C, S, i, j, k):
    forward = C[k, 0, i] <= C[k, 0, j]
    gap = abs(C[k, 0, j] - C[k, 0, i])
    ri = C[k, 1, i]
    rj = C[k, 1, j]
    t = ri * rj
    ss = S[k, 1]
    if forward:
        a = C[k, 4, j] + C[k, 9, i]
        b = C[k, 5, j] + C[k, 10, i]
        c = C[k, 6, j] + C[k, 11, i]
        sign = 1.0
    else:
        a = C[k, 4, i] + C[k, 9, j]
        b = C[k, 5, i] + C[k, 10, j]
        c = C[k, 6, i] + C[k, 11, j]
        sign = -1.0
    tails = a + gap * (b + gap * c)
    G = t * (t - 3.0 * gap + S[k, 5]) + S[k, 3] * gap * gap + S[k, 4] * gap + S[k, 6]
    middle = sign * (G * (C[k, 2, j] - C[k, 2, i]) + (3.0 * gap + 3.0 - t - S[k, 7]) * (ri * C[k, 3, j] - rj * C[k, 3, i]) + ss * (C[k, 7, i] - C[k, 7, j])) / 9.0
    if S[k, 2] != 0.0:
        if forward:
            weight = C[k, 14, i] * C[k, 15, j]
        else:
            weight = C[k, 14, j] * C[k, 15, i]
    else:
        weight = exp(-gap)
    return weight * (tails + middle)


@njit(cache=True)
def _m52opt_workspace(n, d):
    return (np.empty(n), np.empty((d, 16, n)), np.empty((d, 8)), np.empty(n), np.empty(n), np.empty((min(32, n), n)))


@njit(cache=True, fastmath=False)
def _m52opt_contract(I, C, S, D, diagonal, tile, active, Rinv, Rinv_y):
    """Fuse IR, alpha.T J alpha and trace(Rinv J); lower triangle only.

    Rinv is symmetric, as assumed by the original implementation. Each tile
    retains dimension-outer evaluation while bounding temporary memory.
    """
    n = len(I)
    IR = 0.0
    tr = 0.0
    quad = 0.0
    for i in range(n):
        yi = Rinv_y[i]
        IR += I[i] * yi
        tr += Rinv[i, i] * diagonal[i]
        quad += diagonal[i] * yi * yi
    
    if active == 0:
        for i in range(n):
            for j in range(i):
                tr += 2.0 * Rinv[i, j] * I[i] * I[j]
        return IR, IR * IR, tr
    if active == 1:
        for i in range(n):
            yi = Rinv_y[i]
            for j in range(i):
                Jij = D[i] * D[j] * _m52opt_pair_compressed(C, S, i, j, 0)
                tr += 2.0 * Rinv[i, j] * Jij
                quad += 2.0 * Jij * yi * Rinv_y[j]
        return IR, quad, tr
    block = tile.shape[0]
    if n == 0:
        return IR, quad, tr
    for ib in range(0, n, block):
        ie = min(n, ib + block)
        for i in range(ib, ie):
            for j in range(i):
                tile[i - ib, j] = D[i] * D[j]
        for k in range(active):
            for i in range(ib, ie):
                for j in range(i):
                    tile[i - ib, j] *= _m52opt_pair_compressed(C, S, i, j, k)
        for i in range(ib, ie):
            yi = Rinv_y[i]
            for j in range(i):
                Jij = tile[i - ib, j]
                tr += 2.0 * Rinv[i, j] * Jij
                quad += 2.0 * Jij * yi * Rinv_y[j]
    return IR, quad, tr


@njit(cache=True, fastmath=False)
def _m52opt_query(m_row, v_row, w1, Rinv, Rinv_y, length_w, workspace):
    I, C, S, D, diagonal, tile = workspace
    active = _m52opt_prepare(w1, m_row, v_row, length_w, I, C, S, D, diagonal, True)
    _m52opt_compress(C, S, active)
    return _m52opt_contract(I, C, S, D, diagonal, tile, active, Rinv, Rinv_y)


@njit(cache=True, fastmath=False)
def _m52opt_query_withz(m_row, v_row, z_row, w1, global_w1, Rinv, Rinv_y,
                      length_w, inv_len_z, workspace):
    I, C, S, D, diagonal, tile = workspace
    active = _m52opt_prepare(w1, m_row, v_row, length_w, I, C, S, D, diagonal, True)
    _m52opt_compress(C, S, active)
    
    Izi = _matern25_kvec_invlen(global_w1, z_row, inv_len_z)
    for i in range(len(I)):
        I[i] *= Izi[i]
        D[i] *= Izi[i]
        diagonal[i] *= Izi[i] * Izi[i]
    return _m52opt_contract(I, C, S, D, diagonal, tile, active, Rinv, Rinv_y)


@njit(cache=True, fastmath=True, inline='always')
def _m52opt_tail_coefficients(r, s, ss, density):
    f0, f1, f2, f3, f4 = _m52opt_tail(r, s, ss, density)
    A = f0 + 2.0*f1 + (5.0/3.0)*f2 + (2.0/3.0)*f3 + f4/9.0
    B = f0 + (5.0/3.0)*f1 + f2 + (2.0/9.0)*f3
    C = (f0 + f1)/3.0 + f2/9.0
    return A, B, C





@njit(cache=True, fastmath=True)
def Jd_nb(X1, X2, z_m, z_v, ell, ell2, ell3, ell4, inv_ell, inv_ell2):
    """M52OPT-05: compact scalar J; batched predictions use endpoint caching."""
    if z_v == 0.0:
        return (_matern25_det_1d(abs(z_m-X1)*inv_ell)
                * _matern25_det_1d(abs(z_m-X2)*inv_ell))
    lam = SQRT5 * inv_ell
    a = min(X1, X2)
    b = max(X1, X2)
    gap = lam * (b-a)
    ra = lam * (z_m-a)
    rb = lam * (z_m-b)
    ss = lam * lam * z_v
    s = sqrt(ss)
    da = exp(-0.5*ra*ra/ss) * INV_SQRT2PI
    db = exp(-0.5*rb*rb/ss) * INV_SQRT2PI
    Ap, Bp, Cp = _m52opt_tail_coefficients(rb, s, ss, db)
    Am, Bm, Cm = _m52opt_tail_coefficients(-ra, s, ss, da)
    tails = Ap + Am + gap*(Bp+Bm) + gap*gap*(Cp+Cm)
    Pa = s * da
    Pb = s * db
    deltaH = 0.5*(erf(-rb*INV_SQRT2/s)-erf(-ra*INV_SQRT2/s))
    t = ra * rb
    G = (t*(t-3.0*gap+6.0*ss-3.0) + (3.0+ss)*gap*gap
         + (9.0-3.0*ss)*gap + 9.0-3.0*ss+3.0*ss*ss)
    middle = (G*deltaH + (3.0*gap+3.0-t-4.0*ss)*(ra*Pb-rb*Pa)
              + ss*(ra*Pa-rb*Pb))/9.0
    return exp(-gap)*(tails+middle)



@njit(cache=True, fastmath=True)
def Jd0_nb(x1, z_m, z_v, ell, ell2, ell3, ell4, inv_ell, inv_ell2):
    """M52OPT-05: compact diagonal J, including exactly zero variance."""
    if z_v == 0.0:
        value = _matern25_det_1d(abs(z_m-x1)*inv_ell)
        return value * value
    lam = SQRT5 * inv_ell
    r = lam * (z_m-x1)
    ss = lam * lam * z_v
    s = sqrt(ss)
    density = exp(-0.5*r*r/ss) * INV_SQRT2PI
    Ap, Bp, Cp = _m52opt_tail_coefficients(r, s, ss, density)
    Am, Bm, Cm = _m52opt_tail_coefficients(-r, s, ss, density)
    return Ap + Am

# ============================================================
# matern2.5 fast: z is None (4 functions style like sexp)
# ============================================================


@njit(cache=True, fastmath=True)
def link_gp_matern25_noz_serial(m, v, w1, Rinv, Rinv_y, scale, length_w, nugget):
    """Cached exact Matérn-5/2 prediction; no full J allocation."""
    n_pred, d = m.shape
    workspace = _m52opt_workspace(w1.shape[0], d)
    m_new = np.empty(n_pred, dtype=np.float64)
    v_new = np.empty(n_pred, dtype=np.float64)
    for t in range(n_pred):
        IR, quad, tr = _m52opt_query(m[t], v[t], w1, Rinv, Rinv_y, length_w, workspace)
        m_new[t] = IR
        
        v_new[t] = _clip_linked_variance(quad - IR * IR + scale * (1.0 - tr) + scale * nugget)
    return m_new, v_new



@njit(cache=True, parallel=True, fastmath=True)
def link_gp_matern25_noz_parallel(m, v, w1, Rinv, Rinv_y, scale, length_w, nugget):
    """Cached exact Matérn-5/2 prediction, parallel over independent queries."""
    n_pred, d = m.shape
    m_new = np.empty(n_pred, dtype=np.float64)
    v_new = np.empty(n_pred, dtype=np.float64)
    for t in prange(n_pred):
        workspace = _m52opt_workspace(w1.shape[0], d)
        IR, quad, tr = _m52opt_query(m[t], v[t], w1, Rinv, Rinv_y, length_w, workspace)
        m_new[t] = IR
        v_new[t] = _clip_linked_variance(quad - IR * IR + scale * (1.0 - tr) + scale * nugget)
    return m_new, v_new


# ============================================================
# matern2.5 fast: z is not None (4 functions style like sexp)
# ============================================================


@njit(cache=True, fastmath=True)
def link_gp_matern25_withz_serial(m, v, z, w1, global_w1, Rinv, Rinv_y, scale, length_w, inv_len_z, nugget):
    """M52OPT-04/06: same API; cached moments and deterministic global factors."""
    n_pred, d = m.shape
    workspace = _m52opt_workspace(w1.shape[0], d)
    m_new = np.empty(n_pred, dtype=np.float64)
    v_new = np.empty(n_pred, dtype=np.float64)
    for t in range(n_pred):
        IR, quad, tr = _m52opt_query_withz(m[t], v[t], z[t], w1, global_w1,
                                         Rinv, Rinv_y, length_w, inv_len_z, workspace)
        m_new[t] = IR
        v_new[t] = _clip_linked_variance(quad - IR * IR + scale * (1.0 - tr) + scale * nugget)
    return m_new, v_new



@njit(cache=True, parallel=True, fastmath=True)
def link_gp_matern25_withz_parallel(m, v, z, w1, global_w1, Rinv, Rinv_y, scale, length_w, inv_len_z, nugget):
    """M52OPT-04/07: same global-input API; private caches inside prange."""
    n_pred, d = m.shape
    m_new = np.empty(n_pred, dtype=np.float64)
    v_new = np.empty(n_pred, dtype=np.float64)
    for t in prange(n_pred):
        workspace = _m52opt_workspace(w1.shape[0], d)
        IR, quad, tr = _m52opt_query_withz(m[t], v[t], z[t], w1, global_w1,
                                         Rinv, Rinv_y, length_w, inv_len_z, workspace)
        m_new[t] = IR
        v_new[t] = _clip_linked_variance(quad - IR * IR + scale * (1.0 - tr) + scale * nugget)
    return m_new, v_new


@intrinsic
def _fma(typingctx, x, y, z):
    if (x, y, z) != (types.float64,) * 3:
        return

    def codegen(context, builder, signature, args):
        ft = ir.FunctionType(ir.DoubleType(), [ir.DoubleType()] * 3)
        fn = builder.module.declare_intrinsic('llvm.fma', [ir.DoubleType()], fnty=ft)
        return builder.call(fn, args)
    return (types.float64(x, y, z), codegen)


@njit(inline='always')
def _two_sum(a, b):
    s = a + b
    t = s - a
    return (s, a - (s - t) + (b - t))


@njit(inline='always')
def _compensated_dot_add(s, e, a, b):
    p = a * b
    z, carry = _two_sum(s, p)
    return (z, e + carry + _fma(a, b, -p))


_DD_ZERO = (0.0, 0.0)
_DD_ONE = (1.0, 0.0)


def _dd_split(number):
    high = float(number)
    return (high, float(number - Decimal.from_float(high)))


with localcontext() as _decimal_context:
    _decimal_context.prec = 72
    _step = Decimal(2).ln() / 256
    _DD_LOG_STEP = _dd_split(_step)
    _DD_EXP = np.array([_dd_split((_step * i).exp()) for i in range(256)])
    _DD_INV_FACT = np.array([_dd_split(Decimal(1) / math.factorial(i)) for i in range(11)])


@njit(inline='always')
def _dd_add(a, b):
    high, error = _two_sum(a[0], b[0])
    return _two_sum(high, error + (a[1] + b[1]))


@njit(inline='always')
def _dd_sub(a, b):
    return _dd_add(a, (-b[0], -b[1]))


@njit(inline='always')
def _dd_product(a, b):
    high = a * b
    return (high, _fma(a, b, -high))


@njit(inline='always')
def _dd_mul(a, b):
    high, error = _dd_product(a[0], b[0])
    return _two_sum(high, error + a[0] * b[1] + a[1] * b[0])


@njit(inline='always')
def _dd_scale(a, b):
    high, error = _dd_product(a[0], b)
    return _two_sum(high, error + a[1] * b)


@njit(inline='always')
def _dd_div(a, b):
    q = a[0] / b[0]
    remain = _dd_sub(a, _dd_scale(b, q))
    return _two_sum(q, (remain[0] + remain[1]) / b[0])


@njit(inline='always')
def _dd_sqrt(a):
    root = math.sqrt(a[0])
    return _two_sum(root, (_fma(-root, root, a[0]) + a[1]) / (2 * root))


@njit(cache=True)
def _dd_exp(x):
    if x[0] < -746.0:
        return _DD_ZERO
    n = int(math.floor(x[0] / _DD_LOG_STEP[0] + 0.5))
    power, j = divmod(n, 256)
    r = _dd_sub(x, _dd_scale(_DD_LOG_STEP, float(n)))
    value = (_DD_INV_FACT[10, 0], _DD_INV_FACT[10, 1])
    for i in range(9, -1, -1):
        value = _dd_add((_DD_INV_FACT[i, 0], _DD_INV_FACT[i, 1]), _dd_mul(r, value))
    value = _dd_mul((_DD_EXP[j, 0], _DD_EXP[j, 1]), value)
    return (math.ldexp(value[0], power), math.ldexp(value[1], power))


@njit(cache=True)
def _dd_weights(L, alpha, scale):
    """Lower triangle of alpha alpha' - scale (L L')^-1, with off-diagonals doubled."""
    n = len(alpha)
    inverse_L = np.zeros((n, n, 2))
    result = np.zeros_like(inverse_L)
    for i in range(n):
        for j in range(i + 1):
            entry = _DD_ONE if i == j else _DD_ZERO
            for k in range(j, i):
                entry = _dd_sub(entry, _dd_scale(inverse_L[k, j], L[i, k]))
            inverse_L[i, j] = _dd_div(entry, (L[i, i], 0.0))
    for i in range(n):
        for j in range(i + 1):
            entry = _DD_ZERO
            for k in range(i, n):
                entry = _dd_add(entry, _dd_mul(inverse_L[k, i], inverse_L[k, j]))
            entry = _dd_sub(_dd_product(alpha[i], alpha[j]), _dd_scale(entry, scale))
            result[i, j] = _dd_scale(entry, 1.0 if i == j else 2.0)
    return result


@njit(cache=True)
def _linked_needs_precision(x, ell, L, alpha, scale, nugget):
    """Decide once from the fitted posterior, before evaluating any test rows."""
    eps = np.finfo(np.float64).eps
    if scale <= 0.0 or np.min(np.diag(L)) > 2 * np.sqrt(max(nugget, eps)):
        return False
    contribution = np.abs(alpha) * (np.sqrt(eps) / np.sqrt(scale))
    total = np.sum(contribution)
    if nugget < 1e-08 and total >= np.sqrt(0.001):
        return True
    if total < np.sqrt(1e-05):
        return False
    radius = min(1e-05, np.sqrt(max(nugget, eps)) / 32)
    close_mass = 0.0
    for i in range(len(x)):
        for j in range(len(x)):
            if i == j:
                continue
            squared = 0.0
            for k in range(len(ell)):
                delta = (x[i, k] - x[j, k]) / ell[k]
                squared += delta * delta
                if squared >= radius * radius:
                    break
            if squared < radius * radius:
                close_mass += contribution[i]
                break
        if close_mass >= np.sqrt(1e-05):
            return True
    return False


@njit(cache=True)
def _training_bounds(x):
    limits = np.empty((2, x.shape[1]))
    for k in range(x.shape[1]):
        limits[0, k], limits[1, k] = (np.min(x[:, k]), np.max(x[:, k]))
    return limits


@njit(cache=True)
def _m52_precision_domain(amplified, nugget):
    if amplified:
        return (0.01, np.inf, 64.0)
    if nugget < 1e-11:
        return (0.35, 2.0, 10.0)
    return None


@njit(cache=True)
def _linked_weights(alpha, inverse, scale, sexp):
    """The SE contractions visit each off-diagonal once and include its factor of two here."""
    n = len(alpha)
    matrix = np.empty((n, n))
    for i in range(n):
        for j in range(i + 1):
            w = alpha[i] * alpha[j] - scale * (0.5 * (inverse[i, j] + inverse[j, i]))
            if sexp and i != j:
                w *= 2.0
            matrix[i, j] = matrix[j, i] = w
    return matrix


@njit(cache=True, fastmath=True, inline='always')
def _expm1_minus_x_small(x):
    tail = 1 / 720 + x * (1 / 5040 + x * (1 / 40320 + x / 362880))
    return x * x * (1 / 2 + x * (1 / 6 + x * (1 / 24 + x * (1 / 120 + x * tail))))


@njit(cache=True, fastmath=True)
def _se_first_mode_remainder(q, h, u, s, W):
    n = len(q)
    tile = np.zeros((min(32, n), n))
    tail = np.zeros_like(tile)
    total = 0.0
    for ib in range(0, n, tile.shape[0]):
        end = min(ib + tile.shape[0], n)
        for k in range(len(u)):
            for i in range(ib, end):
                for j in range(i + 1):
                    if k == 0:
                        tile[i - ib, j] = u[k, i] * u[k, j]
                        tail[i - ib, j] = s[k, i] * s[k, j]
                    else:
                        tile[i - ib, j] += u[k, i] * u[k, j]
                        tail[i - ib, j] += s[k, i] * s[k, j]
        for i in range(ib, end):
            row = 0.0
            for j in range(i + 1):
                shift = h[i] + h[j]
                ratio = shift + tile[i - ib, j]
                residual = _expm1_minus_x_small(ratio) + (shift + tail[i - ib, j])
                row += W[i, j] * q[j] * residual
            total += q[i] * row
    return total


@njit(cache=True)
def _se_log_ratio_lower_bound(h, U):
    low = 2.0 * np.min(h)
    for k in range(len(U)):
        left = np.min(U[k])
        right = np.max(U[k])
        low += min(left * left, right * right, left * right)
    return low


@njit(inline='always', fastmath=False)
def _se_tail_covariance(qi, qj, bprod, squared_distance, z):
    if z <= 0:
        return qi * qj * math.expm1(z)
    joint = bprod * math.exp(-squared_distance)
    if z < math.log(2.0):
        return -joint * math.expm1(-z)
    return joint - qi * qj


@njit(cache=True, fastmath=True)
def _se_distance_tile(E, first, end, tile):
    for k in range(len(E)):
        for i in range(first, end):
            for j in range(i + 1):
                delta = E[k, i] - E[k, j]
                if k == 0:
                    tile[i - first, j] = delta * delta
                else:
                    tile[i - first, j] += delta * delta


@njit(cache=True, fastmath=True)
def _se_dot_tile(U, first, end, tile):
    for k in range(len(U)):
        for i in range(first, end):
            for j in range(i + 1):
                prod = U[k, i] * U[k, j]
                if k == 0:
                    tile[i - first, j] = prod
                else:
                    tile[i - first, j] += prod


@njit(cache=True, fastmath=True)
def _se_joint_sum(q, B, dist, i0, i1, W):
    total = 0.0
    for i in range(i0, i1):
        row = 0.0
        for j in range(i + 1):
            joint = B[i] * B[j] * math.exp(-dist[i - i0, j])
            row += W[i, j] * (joint - q[i] * q[j])
        total += row
    return total


@njit(cache=True)
def _se_tail_contraction(x, m, v, inv, q, h, U, W, validate=True):
    n, d = x.shape
    scratch = np.empty(n)
    B = np.empty(n)
    E = np.empty((d, n))
    active = _seopt_prepare(x, m, v, inv, scratch, B, E, validate)
    all_positive = _se_log_ratio_lower_bound(h, U) > 1.0
    E = E[:active]
    if not all_positive:
        outside = np.zeros(n, np.bool_)
        count = 0
        for i in range(n):
            bound = abs(h[i])
            for k in range(active):
                bound += 0.5 * U[k, i] * U[k, i]
            outside[i] = bound >= 115.0 or q[i] <= 1e-145
            count += outside[i]
        if 0 < 8 * count <= n:
            qsafe = q.copy()
            hsafe = h.copy()
            features = U.copy()
            for i in range(n):
                if outside[i]:
                    qsafe[i] = 0.0
                    hsafe[i] = 0.0
                    features[:, i] = 0.0
            result = _se_centered_contraction(qsafe, hsafe, features, W)
            for i in range(n):
                if outside[i]:
                    row = 0.0
                    for j in range(n):
                        if outside[j] and j > i:
                            continue
                        z = h[i] + h[j]
                        dist = 0.0
                        for k in range(active):
                            z += U[k, i] * U[k, j]
                            diff = E[k, i] - E[k, j]
                            dist += diff * diff
                        row += W[max(i, j), min(i, j)] * _se_tail_covariance(q[i], q[j], B[i] * B[j], dist, z)
                    result += row
            return result
    tile = np.empty((min(32, n), n))
    dot = np.empty_like(tile)
    result = 0.0
    for i0 in range(0, n, 32):
        i1 = min(n, i0 + 32)
        _se_distance_tile(E, i0, i1, tile)
        if all_positive:
            result += _se_joint_sum(q, B, tile, i0, i1, W)
        else:
            _se_dot_tile(U, i0, i1, dot)
            for i in range(i0, i1):
                row = 0.0
                for j in range(i + 1):
                    z = h[i] + h[j] + dot[i - i0, j]
                    C = _se_tail_covariance(q[i], q[j], B[i] * B[j], tile[i - i0, j], z)
                    row += W[i, j] * C
                result += row
    return result


@njit(cache=True)
def _se_centered_query(x, m, v, inv, L, a, W, scale, eta, validate=True):
    logq, h, U, active = _se_features(x, m, v, inv)
    q = np.exp(logq)
    white = q.copy()
    n = len(q)
    forward_solve_inplace(L, white, n)
    prior = 1.0 - np.dot(white, white)
    mu = np.dot(q, a)
    if active == 0:
        return (mu, scale * (prior + eta))
    Ua = U[:active]
    bound = 2.0 * np.max(np.abs(h)) + np.max(np.sum(Ua ** 2, axis=0))
    min_log_q = np.min(logq)
    if bound > 1 / 32 or min_log_q <= -350.0:
        base = scale * (prior + eta)
        if bound >= 250.0 or min_log_q <= -350.0:
            return (mu, base + _se_tail_contraction(x, m, v, inv, q, h, Ua, W, validate))
        return (mu, base + _se_centered_contraction(q, h, Ua, W))
    S = np.empty((active, n))
    G = np.empty(n)
    propagated = 0.0
    k = 0
    for dim in range(len(m)):
        if v[dim] == 0:
            continue
        w = v[dim] * inv[dim] * inv[dim]
        t = 2 * w / (1 + 2 * w)
        f = math.sqrt(1 + 4 * w) / (1 + 2 * w)
        for i in range(n):
            S[k, i] = t * U[k, i]
            G[i] = q[i] * f * U[k, i]
        propagated += np.dot(G, a) ** 2
        forward_solve_inplace(L, G, n)
        prior -= np.dot(G, G)
        k += 1
    return (mu, scale * (prior + eta) + propagated + _se_first_mode_remainder(q, h, Ua, S, W))


@njit(cache=True, fastmath=False)
def _se_features(x, mean, var, invlen):
    n, d = x.shape
    logq = np.zeros(n)
    shift = np.zeros(n)
    features = np.empty((d, n))
    active = 0
    for k in range(d):
        inv = invlen[k]
        w = var[k] * inv * inv
        a = 1 / (1 + 2 * w)
        log_normalizer = -0.5 * math.log1p(2 * w)
        b = 1 / (1 + 4 * w)
        log_ratio = 0.25 * math.log1p(4 * w * b * w)
        f = 2 * math.sqrt(w * b)
        t = 4 * w * b * (w * a)
        for i in range(n):
            r = (x[i, k] - mean[k]) * inv
            logq[i] += log_normalizer - a * r * r
            shift[i] += log_ratio - t * r * r
            if var[k] > 0:
                features[active, i] = f * r
        if var[k] > 0:
            active += 1
    return (logq, shift, features, active)


@njit(cache=True, fastmath=True)
def _se_centered_contraction(q, shift, features, weights):
    n = len(q)
    tile = np.empty((min(32, n), n))
    total = 0.0
    for start in range(0, n, tile.shape[0]):
        end = min(start + tile.shape[0], n)
        if len(features) != 1:
            _se_dot_tile(features, start, end, tile)
        for i in range(start, end):
            row = 0.0
            if len(features) == 1:
                for j in range(i + 1):
                    ratio = shift[i] + shift[j] + features[0, i] * features[0, j]
                    row += weights[i, j] * q[j] * math.expm1(ratio)
            else:
                for j in range(i + 1):
                    ratio = shift[i] + shift[j] + tile[i - start, j]
                    row += weights[i, j] * q[j] * math.expm1(ratio)
            total += q[i] * row
    return total


@njit(cache=True, fastmath={'contract', 'reassoc'})
def _whiten_modes(L, F):
    n, r = F.shape
    width = 16 if n >= 64 else n
    for start in range(0, n, width):
        end = min(start + width, n)
        if start:
            solved = np.ascontiguousarray(L[start:end, :start])
            F[start:end] -= solved @ F[:start]
        for i in range(start, end):
            for j in range(start, i):
                lij = L[i, j]
                for h in range(r):
                    F[i, h] -= lij * F[j, h]
            inv = 1.0 / L[i, i]
            for h in range(r):
                F[i, h] *= inv


@njit(cache=True, fastmath=True, inline='always')
def _expm1_minus_quadratic(x):
    t = 1 / 1307674368000 + x * (1 / 20922789888000 + x / 355687428096000)
    t = 1 / 39916800 + x * (1 / 479001600 + x * (1 / 6227020800 + x * (1 / 87178291200 + x * t)))
    t = 1 / 5040 + x * (1 / 40320 + x * (1 / 362880 + x * (1 / 3628800 + x * t)))
    t = 1 / 6 + x * (1 / 24 + x * (1 / 120 + x * (1 / 720 + x * t)))
    return x * x * x * t


_SE_INV_FACT = np.array([1.0 / math.factorial(i) for i in range(30)])
_SE_INV_SQRT = np.array([1.0 / math.sqrt(max(1, i)) for i in range(11)])


@njit(cache=True, fastmath=True)
def _se_mode_tile_sum(f, W, dots, first, last, small, order):
    s = 0.0
    for i in range(first, last):
        acc = 0.0
        for j in range(i + 1):
            x = dots[i - first, j]
            if order == 2:
                if small or abs(x) <= 0.5:
                    value = _expm1_minus_quadratic(x)
                else:
                    value = math.expm1(x) - (x + 0.5 * x * x)
            elif order == 1:
                value = 0.5 * x * x + _expm1_minus_quadratic(x) if small or abs(x) <= 0.5 else math.expm1(x) - x
            elif small or abs(x) <= 1.0:
                h = _SE_INV_FACT[order + 17]
                for deg in range(order + 16, order, -1):
                    h = _SE_INV_FACT[deg] + x * h
                x2 = x * x
                x7 = x2 * x2 * x2 * x
                value = x7 * h if order == 6 else x7 * x2 * x2 * h
            elif abs(x) < order + 2.0:
                term = x ** (order + 1) * _SE_INV_FACT[order + 1]
                value = term
                for deg in range(order + 2, order + 96):
                    term *= x / deg
                    old = value
                    value = old + term
                    if value == old:
                        break
            else:
                h = _SE_INV_FACT[order]
                for deg in range(order - 1, 0, -1):
                    h = _SE_INV_FACT[deg] + x * h
                value = math.expm1(x) - x * h
            acc += W[i, j] * f[j] * value
        s += f[i] * acc
    return s


@njit(cache=True)
def _se_projected_query(x, m, v, ell, inv, limits, L, a, W, scale, eta, validate=True):
    n, d = x.shape
    active = 0
    for j in range(d):
        active += int(v[j] > 0)
    if active == 0:
        return _se_centered_query(x, m, v, inv, L, a, W, scale, eta, validate)
    q = np.zeros(n)
    f = np.zeros(n)
    delta = np.zeros(n)
    u = np.empty((active, n))
    col = 0
    for j in range(d):
        w = v[j] / ell[j] / ell[j]
        a2 = 1.0 / (1.0 + 2.0 * w)
        a4 = 1.0 / (1.0 + 4.0 * w)
        lq = -0.5 * math.log1p(2.0 * w)
        lf = -0.25 * math.log1p(4.0 * w)
        lr = 0.25 * math.log1p(4.0 * w * a4 * w)
        shift = 2.0 * w * a4 * a2
        f_u = 2.0 * math.sqrt(w * a4)
        lower, upper = limits[0, j], limits[1, j]
        anchor = 0.5 * (lower + upper)
        if active <= 2 and v[j] > 0.0 and (abs(m[j] - anchor) > ell[j]):
            anchor = min(max(m[j], lower), upper)
        for i in range(n):
            r = (x[i, j] - m[j]) / ell[j]
            bj = (x[i, j] - anchor) / ell[j]
            g = f_u * bj
            if v[j] > 0:
                u[col, i] = g
            q[i] += lq - r * r * a2
            f[i] += lf - r * r * a4 - 0.5 * g * g
            delta[i] += lr + shift * r * r - 0.5 * g * g
        if v[j] > 0:
            col += 1
    maxnorm = 0.0
    for i in range(n):
        s = 0.0
        for k in range(active):
            s += u[k, i] * u[k, i]
        maxnorm = max(maxnorm, s)
        q[i] = math.exp(q[i])
        f[i] = math.exp(f[i])
        delta[i] = q[i] * math.expm1(delta[i]) if abs(delta[i]) < 0.5 else f[i] - q[i]
    if maxnorm > 400.0:
        return _se_centered_query(x, m, v, inv, L, a, W, scale, eta, validate)
    order = 10 if active == 1 else 6 if active == 2 else 2 if active <= 8 else 1
    modes = (11 if active == 1 else 28) if order >= 6 else 1 + active + active * (active + 1) // 2 if order == 2 else 1 + active
    features = np.empty((n, modes))
    for i in range(n):
        fi = f[i]
        if order >= 6:
            u2 = u[1, i] if active == 2 else 0.0
            second = fi
            pos = 0
            for j in range(7 if active == 2 else 1):
                term = second
                for k in range(order + 1 - j):
                    features[i, pos] = term
                    pos += 1
                    term *= u[0, i] * _SE_INV_SQRT[min(k + 1, order)]
                second *= u2 * _SE_INV_SQRT[min(j + 1, 6)]
        else:
            features[i, 0] = fi
            h = 1 + active
            for k in range(active):
                first = fi * u[k, i]
                features[i, 1 + k] = first
                if order == 2:
                    for j in range(k):
                        features[i, h] = first * u[j, i]
                        h += 1
                    features[i, h] = first * u[k, i] * 0.7071067811865476
                    h += 1
    projected = features.T @ a
    mu = np.dot(q, a)
    scatter = np.dot(delta, a) * (projected[0] + mu) + np.dot(projected[1:], projected[1:])
    _whiten_modes(L, features)
    sq0 = 0.0
    sqr = 0.0
    for i in range(n):
        sq0 += features[i, 0] ** 2
        for j in range(1, modes):
            sqr += features[i, j] ** 2
    prior = 1.0 - sq0 - sqr
    dist = np.empty((min(32, n), n))
    rem = 0.0
    for first in range(0, n, 32):
        end = min(n, first + 32)
        _se_dot_tile(u, first, end, dist)
        rem += _se_mode_tile_sum(f, W, dist, first, end, maxnorm <= 0.5, order)
    return (mu, scale * (eta + prior) + scatter + rem)


@njit(inline='always')
def _scaled_difference(x, y, exponent):
    """Return (x-y) scaled by a power of two; either subtraction order can overflow."""
    if math.isfinite(x - y):
        high, low = _two_sum(x, -y)
        return (math.ldexp(high, -exponent), math.ldexp(low, -exponent))
    return _two_sum(math.ldexp(x, -exponent), -math.ldexp(y, -exponent))


@njit(cache=True)
def _se_dd_weights(L, alpha, scale, x, ell):
    """Fold the fixed SE pair factor into the posterior contraction weights."""
    n, d = x.shape
    result = _dd_weights(L, alpha, scale)
    for i in range(n):
        for j in range(i + 1):
            squared_distance = _DD_ZERO
            for k in range(d):
                length, e = math.frexp(ell[k])
                distance = _scaled_difference(x[i, k], x[j, k], e)
                if abs(distance[0]) > 58 * length:
                    result[i, j] = _DD_ZERO
                    break
                r = _dd_div(distance, (length, 0.0))
                squared_distance = _dd_add(squared_distance, _dd_mul(r, r))
            else:
                factor = _dd_exp(_dd_scale(squared_distance, -0.5))
                result[i, j] = _dd_mul(result[i, j], factor)
    return result


@njit(cache=True)
def _se_dd_query(x, m, v, ell, alpha, W, scale, nugget):
    n, d = x.shape
    joint_offsets = np.zeros((n, d, 2))
    keep = np.ones(n, np.bool_)
    exponents = np.zeros((n, 2))
    norm_mean, norm_joint = (_DD_ONE, _DD_ONE)
    for k in range(d):
        _, e = math.frexp(max(ell[k], math.sqrt(v[k])))
        length = math.ldexp(ell[k], -e)
        variance = math.ldexp(v[k], -2 * e)
        length_sq = _dd_product(length, length)
        width_mean = _dd_sqrt(_dd_add(length_sq, (2 * variance, 0.0)))
        width_joint = _dd_sqrt(_dd_add(length_sq, (4 * variance, 0.0)))
        norm_mean = _dd_mul(norm_mean, _dd_div((length, 0.0), width_mean))
        norm_joint = _dd_mul(norm_joint, _dd_div((length, 0.0), width_joint))
        for i in range(n):
            if not keep[i]:
                continue
            delta = _scaled_difference(x[i, k], m[k], e)
            if abs(delta[0]) > 40 * width_joint[0]:
                keep[i] = False
                continue
            offset = _dd_div(delta, width_mean)
            exponents[i] = _dd_sub(exponents[i], _dd_mul(offset, offset))
            joint_offsets[i, k] = _dd_div(delta, width_joint)
    mean = _DD_ZERO
    for i in range(n):
        if keep[i]:
            moment = _dd_mul(norm_mean, _dd_exp(exponents[i]))
            mean = _dd_add(mean, _dd_scale(moment, alpha[i]))
    variance = _dd_sub(_dd_scale(_dd_add(_DD_ONE, (nugget, 0.0)), scale), _dd_mul(mean, mean))
    for i in range(n):
        if not keep[i]:
            continue
        for j in range(i + 1):
            if not keep[j]:
                continue
            distance = _DD_ZERO
            for k in range(d):
                r = _dd_add(joint_offsets[i, k], joint_offsets[j, k])
                distance = _dd_add(distance, _dd_mul(r, r))
            moment = _dd_mul(norm_joint, _dd_exp(_dd_scale(distance, -0.5)))
            variance = _dd_add(variance, _dd_mul(moment, W[i, j]))
    return (mean[0] + mean[1], variance[0] + variance[1])


@njit(cache=True)
def _se_dd_serial(x, m, v, data, response=True):
    mean, variance = (np.empty(len(m)), np.empty(len(m)))
    length, alpha, weights, scale, nugget = data
    for i in range(len(m)):
        mean[i], raw = _se_dd_query(x, m[i], v[i], length, alpha, weights, scale, 0.0)
        if response:
            raw += scale * nugget
        variance[i] = _clip_linked_variance(raw)
    return (mean, variance)


@njit(cache=True, parallel=True)
def _se_dd_parallel(x, m, v, data, response=True):
    mean, variance = (np.empty(len(m)), np.empty(len(m)))
    length, alpha, weights, scale, nugget = data
    for i in prange(len(m)):
        mean[i], raw = _se_dd_query(x, m[i], v[i], length, alpha, weights, scale, 0.0)
        if response:
            raw += scale * nugget
        variance[i] = _clip_linked_variance(raw)
    return (mean, variance)


def _m52_gram_coefficients():
    centered = np.zeros((2, 4, 72))
    projected = np.zeros((2, 6, 120))
    for side, sign in enumerate((1., -1.)):
        centered[side, 0, 0] = 1.
        term = 1.
        for k in range(centered.shape[2] - 1):
            centered[side, 1, k + 1] = term
            if k + 2 < centered.shape[2]:
                centered[side, 2, k + 2] = term
            if k + 3 < centered.shape[2]:
                centered[side, 3, k + 3] = term / (2 * (k + 3))
            term *= sign / (k + 1)
        projected[side, 0, 0] = projected[side, 1, 1] = projected[side, 2, 2] = 1.
        for j in range(projected.shape[2] - 3):
            term = sign ** j / float(math.factorial(j))
            projected[side, 3, j + 3] = term / ((j + 2) * (j + 1))
            projected[side, 4, j + 3] = term / (j + 1)
            projected[side, 5, j + 3] = term / (2 * (j + 3))
    tables = []
    for basis in (centered, projected):
        _, count, n = basis.shape
        table = np.empty((3, count, count, n))
        for g, (left, right) in enumerate(((0, 0), (1, 0), (1, 1))):
            for i in range(count):
                for j in range(count):
                    table[g, i, j] = np.convolve(basis[left, i], basis[right, j])[:n]
        tables.append(table)
    moments = np.ones(120)
    moments[1] = sqrt(2 / pi)
    for k in range(2, len(moments)):
        moments[k] = (k - 1) * moments[k - 2]
    return tables[0], tables[1], moments


_M52_CENTERED_GRAM, _M52_PROJECTED_GRAM, _M52_ABS_MOMENTS = _m52_gram_coefficients()
_M52_CENTERED_DEGREES = np.arange(4)
_M52_PROJECTED_DEGREES = np.array([0, 1, 2, 3, 3, 3])


@njit(cache=True)
def _m52_gram_for_width(width, coefficients, degrees, tolerance):
    k = 0
    factor = 1.
    while True:
        k += 1
        factor *= 2 * width / k
        ratio = 2 * width * sqrt(k + 7) / (k + 1)
        if ratio < 1 and factor * _M52_ABS_MOMENTS[k + 6] / (1 - ratio) < tolerance:
            break
    degree = k + 6
    powers = np.ones(degree)
    for k in range(1, degree):
        powers[k] = powers[k - 1] * width
    count = len(degrees)
    gram = np.zeros((3, count, count, degree))
    totals = np.zeros((3, count, count))
    for g in range(3):
        for i in range(count):
            for j in range(count):
                first = degrees[i] + degrees[j]
                for k in range(first, degree):
                    val = coefficients[g, i, j, k] * powers[k - first]
                    gram[g, i, j, k] = val
                    if k % 2 == 0:
                        totals[g, i, j] += val * _M52_ABS_MOMENTS[k]
    return gram, totals


@njit(cache=True, inline='always')
def _m52_tail_moments(h, dest, j):
    a = abs(h)
    dest[0, j] = 0.5 * _m52opt_erfc(a / sqrt(2.0))
    prob = exp(-0.5 * a * a) / sqrt(2 * pi)
    dest[1, j] = prob
    for k in range(2, len(dest)):
        prob *= a
        if a > 37.0:
            prob = exp((k - 1) * log(a) - 0.5 * a * a - 0.5 * log(2 * pi))
        dest[k, j] = prob + (k - 1) * dest[k - 2, j]
    if h < 0.0:
        for k in range(1, len(dest), 2):
            dest[k, j] = -dest[k, j]


@njit(cache=True, inline='always')
def _m52_branch_coefficients(r, b):
    decay = exp(-r)
    constant = decay * (1. + r + r * r / 3.)
    linear = decay * b * r * (1. + r) / 3.
    quadratic = -decay * b * b * (1. + 3. * r + r * r) / 6.
    return constant, linear, quadratic


@njit(cache=True, inline='always')
def _m52_scaled_branch(distance):
    if distance <= 1.:
        denom = 3. + distance * (3. + distance)
        return (exp(-distance) * denom / 3., distance * (1. + distance) / denom,
                (1. + distance * (3. + distance)) / denom)
    inverse = 1. / distance
    denom = 1. + inverse * (3. + 3. * inverse)
    if distance < 650.:
        anchor = exp(-distance) * (1. + distance + distance * distance / 3.)
    elif np.isfinite(distance):
        anchor = exp(-distance + 2. * log(distance) + log(denom / 3.))
    else:
        anchor = 0.
    return anchor, (1. + inverse) / denom, (1. + inverse * (3. + inverse)) / denom


@njit(cache=True)
def _m52_centered_features(xs, mean, variance, ell):
    n = len(xs)
    lam = sqrt(5.0) / ell
    sd = sqrt(variance)
    s = sd * lam
    gram, totals = _m52_gram_for_width(s, _M52_CENTERED_GRAM, _M52_CENTERED_DEGREES, 1e-21)
    features = np.zeros((n, 26))
    shape = gram.shape[3]
    near = 0
    for i in range(n):
        near += abs((xs[i] - mean) / sd) < 60.0
    pairs = np.empty((shape, near))
    if near:
        pos = 0
        for i in range(n):
            h = (xs[i] - mean) / sd
            if abs(h) < 60.0:
                _m52_tail_moments(h, pairs, pos)
                pos += 1
        tails = np.ascontiguousarray((gram.reshape(48, shape) @ pairs).T)
    else:
        tails = np.empty((0, 48))
    pos = 0
    al = np.empty(4)
    ar = np.empty(4)
    A = np.empty(4)
    for i in range(n):
        h = (xs[i] - mean) / sd
        r = lam * (mean - xs[i])
        if abs(h) >= 60.0:
            above = h > 0.0
            g = 0 if above else 2
            first = 2 if above else 6
            b = s if above else -s
            k0, c1, c2 = _m52_scaled_branch(abs(r))
            A[0] = 1.0
            A[1] = b * c1
            A[2] = -0.5 * b * b * c2
            A[3] = b * b * b
            adj = totals[g, 0, 1] * A[1] + totals[g, 0, 2] * A[2] + totals[g, 0, 3] * A[3]
            qi = A[0] + adj
            A[0] = -adj
            features[i, 0] = qi * k0
            features[i, 1] = xs[i] - mean
            for p in range(4):
                features[i, first + p] = A[p] / qi
            for p in range(4):
                for q in range(4):
                    z = features[i, first + q]
                    if above:
                        features[i, 10 + p] += z * totals[0, q, p]
                    else:
                        features[i, 10 + p] += z * totals[1, q, p]
                        features[i, 18 + p] += z * totals[2, p, q]
            continue
        tail = tails[pos].reshape(3, 4, 4)
        pos += 1
        al[0], al[1], al[2] = _m52_branch_coefficients(-r, s)
        ar[0], ar[1], ar[2] = _m52_branch_coefficients(r, -s)
        al[3] = al[0] * s * s * s
        ar[3] = ar[0] * (-s) * (-s) * (-s)
        k0 = ar[0] if h < 0 else al[0]
        jump = _m52_branch_jump(abs(r))
        al[0] = jump if h < 0 else 0.0
        ar[0] = jump if h >= 0 else 0.0
        adj = 0.0
        for p in range(4):
            if h < 0.0:
                adj += tail[0, 0, p] * al[p] + (totals[2, 0, p] - tail[2, 0, p]) * ar[p]
            else:
                adj += (totals[0, 0, p] - tail[0, 0, p]) * al[p] + tail[2, 0, p] * ar[p]
        qi = k0 + adj
        al[0] -= adj
        ar[0] -= adj
        features[i, 0] = qi
        features[i, 1] = xs[i] - mean
        for p in range(4):
            al[p] /= qi
            ar[p] /= qi
            features[i, 2 + p] = al[p]
            features[i, 6 + p] = ar[p]
        for p in range(4):
            tmp1 = 0.0
            tmp2 = 0.0
            base1 = 0.0
            for q in range(4):
                if h < 0.0:
                    tmp1 += al[q] * tail[0, q, p] - ar[q] * tail[1, q, p]
                    tmp2 += al[q] * tail[1, p, q] + ar[q] * (totals[2, p, q] - tail[2, p, q])
                    base1 += ar[q] * totals[1, q, p]
                else:
                    tmp1 += al[q] * (totals[0, q, p] - tail[0, q, p]) + ar[q] * tail[1, q, p]
                    tmp2 += ar[q] * tail[2, p, q] - al[q] * tail[1, p, q]
            if h < 0.0:
                features[i, 22 + p] = tmp1
                features[i, 18 + p] = tmp2
                features[i, 10 + p] = tmp1 + base1
            else:
                features[i, 10 + p] = tmp1
                features[i, 14 + p] = tmp2
    return features


@njit(cache=True)
def _m52_centered_query(x, m, v, ell, L, alpha, W, scale, eta):
    d_active = np.count_nonzero(v)
    n = len(x)
    f = np.empty((d_active, n, 26))
    q = np.ones(n)
    a = 0
    for k in range(len(m)):
        if v[k] > 0:
            f[a] = _m52_centered_features(x[:, k], m[k], v[k], ell[k])
            for i in range(n):
                q[i] *= f[a, i, 0]
            a += 1
        else:
            for i in range(n):
                q[i] *= _matern25_det_1d(abs(x[i, k] - m[k]) / ell[k])
    w = q.copy()
    for i in range(n):
        b = q[i]
        for j in range(i):
            b -= L[i, j] * w[j]
        w[i] = b / L[i, i]
    base = scale * (1 - np.dot(w, w) + eta)
    total = correction = 0.0
    if d_active:
        tile = np.empty((min(n, 32), n))
        for start in range(0, n, 32):
            end = min(start + 32, n)
            _m52_centered_tile(f, start, end, tile)
            for i in range(start, end):
                for j in range(i + 1):
                    weighted = W[i, j] * tile[i - start, j] * q[i] * q[j] * (1.0 if i == j else 2.0)
                    y = weighted - correction
                    new = total + y
                    correction = new - total - y
                    total = new
    return (q @ alpha, base + total)


@njit(cache=True)
def _m52_branch_jump(a):
    """k_continuation(-a) - k(a); all positive terms for a>=0."""
    t = 2.0 / 45.0 * a ** 5
    value = t
    p = 5
    while t != 0.0:
        t *= a * a * (p + 1) / ((p - 3) * (p + 1) * (p + 2))
        new = value + t
        if new == value:
            break
        value = new
        p += 2
    return value


@njit(cache=True, fastmath=True, inline='always')
def _m52_centered_pair(f, i, j):
    il, ir = (i, j) if f[i, 1] <= f[j, 1] else (j, i)
    u, v = (10, 14) if f[ir, 1] >= 0.0 else (22, 18)
    out = 0.0
    for p in range(4):
        out += f[il, u + p] * f[ir, 2 + p] + f[il, 6 + p] * f[ir, v + p]
    return out


@njit(cache=True, fastmath=True)
def _m52_centered_tile(f, ib, ie, tile):
    for i in range(ib, ie):
        for j in range(i + 1):
            tile[i - ib, j] = _m52_centered_pair(f[0], i, j)
    for k in range(1, len(f)):
        for i in range(ib, ie):
            for j in range(i + 1):
                old = tile[i - ib, j]
                one = _m52_centered_pair(f[k], i, j)
                tile[i - ib, j] = old + one + old * one


@njit(cache=True)
def _m52_branch_jump_derivatives(r):
    a = abs(r)
    term = 2.0 / 45.0
    j0 = j1 = j2 = 0.0
    k = 5
    while True:
        vm = term * a ** 3
        v0 = vm * a * a
        v1 = k * vm * a
        v2 = k * (k - 1) * vm
        if j0 + v0 == j0 and j1 + v1 == j1 and (j2 + v2 == j2):
            break
        j0 += v0
        j1 += v1
        j2 += v2
        term *= a * a / ((k - 3) * (k + 2))
        k += 2
    return (j0, j1 if r >= 0 else -j1, j2)


@njit(cache=True)
def _m52_projected_coefficients(r, b):
    k0, a1, a2 = _m52_branch_coefficients(r, b)
    return (k0, a1, a1 * b + a2, a1 * b * b, a2 * b, k0 * b * b * b)


@njit(cache=True)
def _m52_projected_features(xs, mean, var, ell):
    n = len(xs)
    sd = sqrt(var)
    lam = sqrt(5.0) / ell
    s = lam * sd
    gr, ft = _m52_gram_for_width(s, _M52_PROJECTED_GRAM, _M52_PROJECTED_DEGREES, 1e-22)
    size = gr.shape[-1]
    moments = np.zeros((size, n))
    for i in range(n):
        h = (xs[i] - mean) / sd
        if abs(h) < 60.0:
            _m52_tail_moments(h, moments, i)
    prod = np.ascontiguousarray((gr.reshape(108, size) @ moments).T).reshape(n, 3, 6, 6)
    f = np.zeros((n, 40))
    for i in range(n):
        r = (mean - xs[i]) * lam
        h = (xs[i] - mean) / sd
        f[i, 1] = xs[i] - mean
        tail = prod[i]
        left = tail if h < 0 else ft - tail
        right = ft - tail if h < 0 else tail
        if abs(h) >= 60.0:
            anchor, d1, d2 = _m52_scaled_branch(abs(r))
            b = s if h > 0 else -s
            c1 = b * d1
            a2 = -0.5 * b * b * d2
            c2 = c1 * b + a2
            al = np.zeros(6)
            rightb = np.zeros(6)
            target = al if h > 0 else rightb
            target[3] = c1 * b * b
            target[4] = a2 * b
            target[5] = b * b * b
            k0 = 1.0
        else:
            anchor = 1.0
            pl = _m52_projected_coefficients(-r, s)
            pr = _m52_projected_coefficients(r, -s)
            primary = pr if h < 0 else pl
            k0, c1, c2 = primary[:3]
            al = np.zeros(6)
            rightb = np.zeros(6)
            for j in range(3, 6):
                al[j] = pl[j]
                rightb[j] = pr[j]
            target = al if h < 0 else rightb
            j0, j1, j2 = _m52_branch_jump_derivatives(r)
            target[0] = j0
            target[1] = j1 * s
            target[2] = j2 * s * s * 0.5
        e = 0.0
        g = 0.0
        e2 = 0.0
        for j in range(6):
            e += al[j] * left[0, 0, j] + rightb[j] * right[2, 0, j]
            g += al[j] * left[0, 1, j] + rightb[j] * right[2, 1, j]
            e2 += al[j] * left[0, 2, j] + rightb[j] * right[2, 2, j]
        b2 = 0.5 * (e2 - e)
        qi = k0 + (c2 + e)
        f[i, 0] = anchor * qi
        f[i, 2] = (c1 + g) / qi
        f[i, 3] = (c2 + b2) / qi
        for j in range(6):
            off = b2 - e if j == 0 else -g if j == 1 else -b2 if j == 2 else 0.0
            al[j] = (al[j] + off) / qi
            rightb[j] = (rightb[j] + off) / qi
            f[i, 4 + j] = al[j]
            f[i, 10 + j] = rightb[j]
        for p in range(6):
            for j in range(6):
                f[i, 16 + p] += al[j] * left[0, j, p] + rightb[j] * right[1, j, p]
                f[i, 22 + p] += rightb[j] * right[2, p, j] - al[j] * right[1, p, j]
                f[i, 28 + p] += rightb[j] * right[2, p, j] + al[j] * left[1, p, j]
                f[i, 34 + p] += al[j] * left[0, j, p] - rightb[j] * left[1, j, p]
    return f


@njit(cache=True, inline='always', fastmath=True)
def _m52_projected_pair(f, i, j):
    il, ir = (i, j) if f[i, 1] <= f[j, 1] else (j, i)
    u, v = (16, 22) if f[ir, 1] >= 0 else (34, 28)
    val = 0.0
    for k in range(6):
        val += f[il, u + k] * f[ir, 4 + k] + f[il, 10 + k] * f[ir, v + k]
    return val


@njit(cache=True)
def _project_mode(g, L, alpha, scale):
    y = np.dot(g, alpha)
    forward_solve_inplace(L, g, len(g))
    return y * y - scale * np.dot(g, g)


@njit(cache=True)
def _m52_projected_query(x, m, v, ell, L, a, W, scale, eta):
    n = len(x)
    na = np.count_nonzero(v)
    f = np.empty((na, n, 40))
    q = np.ones(n)
    active = 0
    for k in range(len(m)):
        if v[k] > 0:
            f[active] = _m52_projected_features(x[:, k], m[k], v[k], ell[k])
            q *= f[active, :, 0]
            active += 1
        else:
            for i in range(n):
                q[i] *= _matern25_det_1d(abs(x[i, k] - m[k]) / ell[k])
    g = q.copy()
    forward_solve_inplace(L, g, n)
    result = scale * (1.0 - np.dot(g, g) + eta)
    for k in range(na):
        result += _project_mode(q * f[k, :, 2], L, a, scale)
        result += 2.0 * _project_mode(q * f[k, :, 3], L, a, scale)
        for l in range(k):
            result += _project_mode(q * f[k, :, 2] * f[l, :, 2], L, a, scale)
    rem = 0.0
    corr = 0.0
    for i in range(n):
        for j in range(i + 1):
            sub = 0.0
            big = 0.0
            after = 0.0
            for k in range(na):
                u = f[k, i, 2] * f[k, j, 2]
                z = 2 * f[k, i, 3] * f[k, j, 3]
                tail = _m52_projected_pair(f[k], i, j)
                delta = z + tail
                c = u + delta
                sub += tail + after * c + big * delta
                after += delta + (big + after) * c
                big += u
            val = W[i, j] * q[i] * q[j] * (1.0 if i == j else 2.0) * sub - corr
            nxt = rem + val
            corr = nxt - rem - val
            rem = nxt
    return (np.dot(q, a), result + rem)


@njit(cache=True)
def _m52_middle_moments(C, S, active):
    n = C.shape[2]
    vals = np.zeros((active, n, 5))
    selected = np.zeros(active, np.bool_)
    wide = np.any(S[:active, 0] > 64.0)
    for k in range(active):
        s = S[k, 0]
        r0 = C[k, 0, 0] + C[k, 1, 0]
        span = np.max(np.abs(C[k, 0]))
        extent = span / s
        if s < 2.0 or abs(r0 / s) * extent + extent * extent * 0.5 > 1.0 or (span > 4.0 and not wide):
            continue
        selected[k] = True
        g0 = math.exp(-0.5 * (r0 / s) ** 2) / (math.sqrt(2 * math.pi) * s)
        for i in range(n):
            u = C[k, 0, i]
            b = r0 / s * (u / s)
            c = -(u / s) ** 2
            v = 1.0
            prev = 0.0
            acc = np.zeros(5)
            for j in range(49):
                for p in range(5):
                    acc[p] += v / (j + p + 1)
                prev, v = (v, (b * v + c * prev) / (j + 1))
            fac = g0 * u
            for p in range(5):
                vals[k, i, p] = fac * acc[p]
                fac *= u
    return (selected, vals)


@njit(cache=True, inline='always')
def _m52_middle_pair(C, k, i, j, T):
    if C[k, 0, j] < C[k, 0, i]:
        i, j = (j, i)
    lo, hi = (C[k, 0, i], C[k, 0, j])
    gap = hi - lo
    left0 = 1.0 - lo + lo * lo / 3.0
    right0 = 1.0 + hi + hi * hi / 3.0
    left1 = 1.0 - 2.0 * lo / 3.0
    right1 = -1.0 - 2.0 * hi / 3.0
    g0 = left0 * right0
    g1 = left1 * right0 + left0 * right1
    g2 = (left0 + right0) / 3.0 + left1 * right1
    g3 = (left1 + right1) / 3.0
    middle = (g0 * (T[k, j, 0] - T[k, i, 0]) + g1 * (T[k, j, 1] - T[k, i, 1])
              + g2 * (T[k, j, 2] - T[k, i, 2]) + g3 * (T[k, j, 3] - T[k, i, 3])
              + (T[k, j, 4] - T[k, i, 4]) / 9.)
    tails = C[k, 4, j] + C[k, 9, i] + gap * (C[k, 5, j] + C[k, 10, i] + gap * (C[k, 6, j] + C[k, 11, i]))
    return math.exp(-gap) * (tails + middle)


@njit(cache=True)
def _m52_raw_query(m, v, x, rinv, alpha, ell, scale, eta, use_middle):
    """Compensated raw contraction for the unprojected Matérn branch."""
    n = x.shape[0]
    q, C, S, D, diagonal, tile = _m52opt_workspace(n, len(m))
    active = _m52opt_prepare(x, m, v, ell, q, C, S, D, diagonal, True, False)
    if use_middle:
        selected, moments = _m52_middle_moments(C, S, active)
    _m52opt_compress(C, S, active)
    mu = 0.0
    e_mu = 0.0
    for i in range(n):
        mu, e_mu = _compensated_dot_add(mu, e_mu, q[i], alpha[i])
    mu += e_mu
    quad, eq, tr, et = (0.0, 0.0, 0.0, 0.0)
    block = tile.shape[0]
    for ib in range(0, n, block):
        end = min(ib + block, n)
        for i in range(ib, end):
            for j in range(i):
                tile[i - ib, j] = D[i] * D[j]
        for k in range(active):
            if use_middle and selected[k]:
                for i in range(ib, end):
                    for j in range(i):
                        tile[i - ib, j] *= _m52_middle_pair(C, k, i, j, moments)
            else:
                for i in range(ib, end):
                    for j in range(i):
                        tile[i - ib, j] *= _m52opt_pair_compressed(C, S, i, j, k)
        for i in range(ib, end):
            row, er, trace, ec = (0.0, 0.0, 0.0, 0.0)
            for j in range(i):
                J = tile[i - ib, j]
                row, er = _compensated_dot_add(row, er, J, alpha[j])
                trace, ec = _compensated_dot_add(trace, ec, J, rinv[i, j])
            di = diagonal[i]
            row, er = _compensated_dot_add(2 * row, 2 * er, di, alpha[i])
            trace, ec = _compensated_dot_add(2 * trace, 2 * ec, di, rinv[i, i])
            quad, eq = _compensated_dot_add(quad, eq, row, alpha[i])
            eq = _fma(er, alpha[i], eq)
            tr, carry = _two_sum(tr, trace)
            et += ec + carry
    qvar = _fma(-mu, mu, quad) + eq
    return (mu, qvar + scale * (1 - tr + (eta - et)))


_M52_BINOMIAL = np.array(((1., 0., 0., 0., 0.),
                          (1., 1., 0., 0., 0.),
                          (1., 2., 1., 0., 0.),
                          (1., 3., 3., 1., 0.),
                          (1., 4., 6., 4., 1.)))


_DD_SQRT5 = (SQRT5, -1.0864230407365012e-16)
_DD_INV_SQRT2PI = (INV_SQRT2PI, -2.49232720227773e-17)


@njit(inline='always')
def _dd_neg(value):
    return (-value[0], -value[1])


@njit(inline='always')
def _dd_at(values, i):
    return (values[i, 0], values[i, 1])


@njit(cache=True)
def _dd_normal_cdf_pdf(x):
    """Phi(x) and phi(x) from their analytic series or Mills continued fraction."""
    neg = x[0] < 0.0
    u = _dd_neg(x) if neg else x
    den = _dd_scale(_dd_mul(u, u), -0.5)
    density = _dd_mul(_dd_exp(den), _DD_INV_SQRT2PI)
    if u[0] < 4.0:
        s = _DD_ONE
        t = _DD_ONE
        for j in range(1, 170):
            t = _dd_div(_dd_mul(t, den), (float(j), 0.0))
            z = _dd_div(t, (float(2 * j + 1), 0.0))
            s = _dd_add(s, z)
            if abs(z[0]) < 1e-34:
                break
        tail = _dd_sub((0.5, 0.0), _dd_mul(_dd_mul(s, u), _DD_INV_SQRT2PI))
    else:
        f = u
        c = u
        d = _DD_ZERO
        for j in range(1, 220):
            a = (float(j), 0.0)
            d = _dd_div(_DD_ONE, _dd_add(u, _dd_mul(a, d)))
            c = _dd_add(u, _dd_div(a, c))
            delta = _dd_mul(c, d)
            f = _dd_mul(f, delta)
            if abs(delta[0] - 1.0 + delta[1]) < 1e-31:
                break
        tail = _dd_div(density, f)
    return (tail if neg else _dd_sub(_DD_ONE, tail), density)


@njit(cache=True)
def _dd_lower_tail_moments(h, b, inv_sd=None):
    """Tilted lower moments in the integration coordinate, optionally in kernel units."""
    shift = h
    depth = 48
    if inv_sd is not None:
        inv_var = _dd_mul(inv_sd, inv_sd)
        shift = _dd_mul(h, inv_var)
        depth = 16
    lam = _dd_sub(b, shift)
    ratios = np.empty((5, 2))
    ratio = _DD_ZERO
    for k in range(depth, 0, -1):
        next_ratio = ratio if inv_sd is None else _dd_mul(ratio, inv_var)
        ratio = _dd_div((float(k), 0.0), _dd_add(lam, next_ratio))
        if k < 5:
            ratios[k] = ratio
    exponent = _dd_mul(h, _dd_sub(b, _dd_scale(shift, 0.5)))
    density = _dd_mul(_dd_exp(exponent), _DD_INV_SQRT2PI)
    if inv_sd is not None:
        density = _dd_mul(density, inv_sd)
        ratio = _dd_mul(ratio, inv_var)
    weighted = _dd_div(density, _dd_add(lam, ratio))
    moment = np.empty((5, 2))
    moment[0] = weighted
    for p in range(1, 5):
        weighted = _dd_mul(weighted, _dd_at(ratios, p))
        moment[p] = _dd_neg(weighted) if p % 2 else weighted
    for k in range(4):
        for p in range(4, k, -1):
            moment[p] = _dd_add(_dd_at(moment, p), _dd_mul(h, _dd_at(moment, p - 1)))
    return moment


@njit(cache=True)
def _dd_tilted_moments(h, b):
    """Integrals of z^0..4 exp(bz) under N(0,1) up through h."""
    if b[0] >= 16.0 and (b[0] - h[0] >= 12.0):
        return _dd_lower_tail_moments(h, b)
    if h[0] - b[0] > 42.0:
        u = _DD_ZERO
        p = _DD_ONE
        density = _DD_ZERO
    elif h[0] - b[0] < -42.0:
        return np.zeros((5, 2))
    else:
        u = _dd_sub(h, b)
        p, density = _dd_normal_cdf_pdf(u)
    t = np.empty((5, 2))
    t[0] = p
    t[1] = _dd_neg(density)
    g = density
    for j in range(2, 5):
        g = _dd_mul(g, u)
        t[j] = _dd_sub(_dd_scale(_dd_at(t, j - 2), float(j - 1)), g)
    factor = _dd_exp(_dd_scale(_dd_mul(b, b), 0.5))
    out = np.empty_like(t)
    for j in range(5):
        val = _DD_ZERO
        for k in range(j + 1):
            val = _dd_add(_dd_mul(val, b), _dd_scale(_dd_at(t, k), _M52_BINOMIAL[j, k]))
        out[j] = _dd_mul(factor, val)
    return out


@njit(cache=True)
def _dd_m52_polynomial(r, s):
    out = np.empty((3, 2))
    e = _dd_exp(_dd_neg(r))
    tr = _dd_div(r, (3.0, 0.0))
    out[0] = _dd_mul(e, _dd_add(_DD_ONE, _dd_mul(r, _dd_add(_DD_ONE, tr))))
    out[1] = _dd_mul(_dd_mul(e, s), _dd_add(_DD_ONE, _dd_scale(tr, 2.0)))
    out[2] = _dd_mul(e, _dd_div(_dd_mul(s, s), (3.0, 0.0)))
    return out


@njit(cache=True)
def _dd_polynomial_integral(a, b):
    t = _DD_ZERO
    for j in range(3):
        t = _dd_add(t, _dd_mul(_dd_at(a, j), _dd_at(b, j)))
    return t


@njit(cache=True)
def _dd_wide_middle(h, inv_sd):
    """Integrals from zero to h of t^p times the N(0, sd²) density."""
    z = _dd_mul(h, inv_sd)
    arg = _dd_scale(_dd_mul(z, z), -0.5)
    term = _DD_ONE
    sums = np.empty((5, 2))
    for p in range(5):
        sums[p] = _dd_div(_DD_ONE, (float(p + 1), 0.0))
    for j in range(1, 80):
        term = _dd_div(_dd_mul(term, arg), (float(j), 0.0))
        for p in range(5):
            sums[p] = _dd_add(_dd_at(sums, p), _dd_div(term, (float(2 * j + p + 1), 0.0)))
        if abs(term[0]) < 1e-34:
            break
    scale = _dd_mul(z, _DD_INV_SQRT2PI)
    for p in range(5):
        sums[p] = _dd_mul(_dd_at(sums, p), scale)
        scale = _dd_mul(scale, h)
    return sums


@njit(cache=True)
def _m52_dd_features(xs, m, v, ell):
    n = len(xs)
    feat = np.empty((n, 13, 2))
    lam = _dd_div(_DD_SQRT5, (ell, 0.0))
    sd = _dd_sqrt((v, 0.0)) if v > 0 else _DD_ZERO
    wide = sd[0] > (64.0 / SQRT5) * ell
    if wide:
        inv_sd = _dd_div((ell, 0.0), _dd_mul(_DD_SQRT5, sd))
        slope = _DD_ONE
    else:
        slope = _dd_mul(sd, lam)
    for i in range(n):
        r = _dd_mul(_dd_sub((m, 0.0), (xs[i], 0.0)), lam)
        if v == 0:
            r = _dd_neg(r) if r[0] < 0 else r
            feat[i, 12] = _dd_at(_dd_m52_polynomial(r, _DD_ZERO), 0)
            continue
        if wide:
            knot = _dd_neg(r)
            pl = _dd_lower_tail_moments(knot, _DD_ONE, inv_sd)
            pr = _dd_lower_tail_moments(r, _DD_ONE, inv_sd)
            lower = _dd_lower_tail_moments(knot, (2.0, 0.0), inv_sd)
            upper = _dd_lower_tail_moments(r, (2.0, 0.0), inv_sd)
            center = _dd_wide_middle(knot, inv_sd)
        else:
            if abs(r[0]) > 48.0 * slope[0]:
                knot = (-50.0, 0.0) if r[0] > 0.0 else (50.0, 0.0)
            else:
                knot = _dd_div(_dd_neg(r), slope)
            pl = _dd_tilted_moments(knot, slope)
            pr = _dd_tilted_moments(_dd_neg(knot), slope)
            center = _dd_tilted_moments(knot, _DD_ZERO)
            lower = _dd_tilted_moments(knot, _dd_scale(slope, 2.0))
            upper = _dd_tilted_moments(_dd_neg(knot), _dd_scale(slope, 2.0))
        left = _dd_m52_polynomial(_dd_neg(r), _dd_neg(slope))
        right = _dd_m52_polynomial(r, slope)
        for z in (1, 3):
            upper[z] = _dd_neg(_dd_at(upper, z))
            pr[z] = _dd_neg(_dd_at(pr, z))
        for j in range(3):
            feat[i, j] = _dd_at(left, j)
            feat[i, j + 3] = _dd_at(right, j)
        for j in range(3):
            au = _DD_ZERO
            aw = _DD_ZERO
            for k in range(3):
                au = _dd_add(au, _dd_sub(
                    _dd_mul(_dd_at(left, k), _dd_at(lower, j + k)),
                    _dd_mul(_dd_at(right, k), _dd_at(center, j + k))))
                aw = _dd_add(aw, _dd_add(
                    _dd_mul(_dd_at(left, k), _dd_at(center, j + k)),
                    _dd_mul(_dd_at(right, k), _dd_at(upper, j + k))))
            feat[i, 6 + j] = au
            feat[i, 9 + j] = aw
        feat[i, 12] = _dd_add(_dd_polynomial_integral(left, pl), _dd_polynomial_integral(right, pr))
    return feat


@njit(cache=True)
def _m52_dd_query(x, m, v, ell, L, a, weights, scale, eta):
    n, d = x.shape
    features = np.empty((d, n, 13, 2))
    q = np.empty((n, 2))
    for i in range(n):
        q[i] = _DD_ONE
    for k in range(d):
        features[k] = _m52_dd_features(x[:, k], m[k], v[k], ell[k])
        for i in range(n):
            q[i] = _dd_mul(_dd_at(q, i), _dd_at(features[k, i], 12))
    mu = _DD_ZERO
    for i in range(n):
        mu = _dd_add(mu, _dd_scale(_dd_at(q, i), a[i]))
    g = q.copy()
    for i in range(n):
        z = _dd_at(q, i)
        for j in range(i):
            z = _dd_sub(z, _dd_scale(_dd_at(g, j), L[i, j]))
        g[i] = _dd_div(z, (L[i, i], 0.0))
    prior = _dd_add(_DD_ONE, (eta, 0.0))
    for i in range(n):
        prior = _dd_sub(prior, _dd_mul(_dd_at(g, i), _dd_at(g, i)))
    val = _dd_scale(prior, scale)
    for i in range(n):
        for j in range(i + 1):
            joint = _DD_ONE
            for k in range(d):
                if v[k] == 0:
                    J = _dd_mul(_dd_at(features[k, i], 12), _dd_at(features[k, j], 12))
                else:
                    l, t = (i, j) if x[i, k] <= x[j, k] else (j, i)
                    J = _DD_ZERO
                    for p in range(3):
                        J = _dd_add(J, _dd_mul(_dd_at(features[k, l], 6 + p), _dd_at(features[k, t], p)))
                        J = _dd_add(J, _dd_mul(_dd_at(features[k, l], 3 + p), _dd_at(features[k, t], 9 + p)))
                joint = _dd_mul(joint, J)
            cov = _dd_sub(joint, _dd_mul(_dd_at(q, i), _dd_at(q, j)))
            val = _dd_add(val, _dd_mul(weights[i, j], cov))
    return (mu[0] + mu[1], val[0] + val[1])


@njit(cache=True)
def _m52_use_precision(mean, variance, ell, limits, domain):
    width = 0.0
    distance = 0.0
    for k in range(len(ell)):
        width = max(width, sqrt(variance[k]) * (sqrt(5.0) / ell[k]))
        distance = max(distance, max(abs(mean[k] - limits[0, k]), abs(mean[k] - limits[1, k])) / ell[k])
    lower, upper, radius = domain
    return lower <= width <= upper and distance < radius


@njit(cache=True)
def _m52_precision_rows(mean, variance, ell, limits, domain):
    selected = np.empty(len(mean), np.bool_)
    for i in range(len(mean)):
        selected[i] = _m52_use_precision(mean[i], variance[i], ell, limits, domain)
    return selected


@njit(cache=True)
def _m52_use_middle_moments(m, v, ell, limits):
    wide = False
    convergent = False
    for j in range(len(m)):
        s = np.sqrt(v[j]) * (SQRT5 / ell[j])
        wide = wide or s > 64.0
        if s < 2.0:
            continue
        r = (m[j] - (0.5 * limits[0, j] + 0.5 * limits[1, j])) * (np.sqrt(5.0) / ell[j])
        extent = (limits[1, j] - limits[0, j]) * (0.5 * np.sqrt(5.0) / ell[j])
        if abs(r / s) * (extent / s) + 0.5 * (extent / s) ** 2 <= 1.0:
            if extent <= 4.0:
                return True
            convergent = True
    return wide and convergent


@njit(cache=True)
def _linked_query(sexp, x, m, v, ell, inv, limits, L, a, ri, W, scale, nugget,
                  precision_weights=None, selected=None, row=0, validate=True, response=True):
    if selected is not None and selected[row]:
        mean, variance = _m52_dd_query(x, m, v, ell, L, a, precision_weights, scale, 0.0)
    elif sexp:
        if nugget <= 1e-09 or (nugget <= 1e-07 and len(ell) <= 2):
            mean, variance = _se_projected_query(x, m, v, ell, inv, limits, L, a, W, scale, 0.0, validate)
        else:
            mean, variance = _se_centered_query(x, m, v, inv, L, a, W, scale, 0.0, validate)
    else:
        broad = _m52_use_middle_moments(m, v, ell, limits)
        width = 0.0
        if not broad:
            for j in range(len(v)):
                width = max(width, sqrt(v[j]) * (sqrt(5.0) / ell[j]))
        if not broad and width <= 0.2:
            if nugget < 1e-09 and width > 0.0:
                mean, variance = _m52_projected_query(x, m, v, ell, L, a, W, scale, 0.0)
            else:
                mean, variance = _m52_centered_query(x, m, v, ell, L, a, W, scale, 0.0)
        elif not broad and nugget <= 1e-07 and width <= 0.5:
            mean, variance = _m52_projected_query(x, m, v, ell, L, a, W, scale, 0.0)
        else:
            mean, variance = _m52_raw_query(m, v, x, ri, a, ell, scale, 0.0, broad)
    if response:
        variance += scale * nugget
    return mean, variance


@njit(cache=True)
def _linked_serial(sexp, x, m, v, data, weights=None, selected=None, response=True):
    mu = np.empty(len(m))
    var = np.empty(len(m))
    for i in range(len(m)):
        mu[i], raw = _linked_query(sexp, x, m[i], v[i], *data, weights, selected, i, False, response)
        var[i] = _clip_linked_variance(raw)
    return (mu, var)


@njit(cache=True, parallel=True)
def _linked_parallel(sexp, x, m, v, data, weights=None, selected=None, response=True):
    mu = np.empty(len(m))
    var = np.empty(len(m))
    for i in prange(len(m)):
        mu[i], raw = _linked_query(sexp, x, m[i], v[i], *data, weights, selected, i, False, response)
        var[i] = _clip_linked_variance(raw)
    return (mu, var)


from math import log, log1p, isfinite

@njit(cache=True, fastmath=False, inline='never')
def _m5_cost(t):
    """Evaluate t-log(1+t+t*t/3) without dangerous intermediates."""
    if not isfinite(t):
        return t
    if t <= 0.001:
        t2 = t * t
        return t2 * (1.0 / 6.0 + t2 * (-1.0 / 36.0 + t * (1.0 / 45.0 - t / 81.0)))
    if t <= 1.0:
        return t - log1p(t + t * t / 3.0)
    u = 1.0 / t
    return t - 2.0 * log(t) + log(3.0) - log1p(3.0 * u + 3.0 * u * u)

@njit(cache=True, fastmath=False, inline='never')
def _m5_log_pair(x, z, lengths, mode):
    """mode: 0 already scaled; 1 inverse lengths; 2 original lengths."""
    total = 0.0
    correction = 0.0
    for k in range(x.size):
        delta = x[k] - z[k]
        if mode == 0:
            r = abs(delta)
        else:
            ell = lengths[0] if lengths.size == 1 else lengths[k]
            if mode == 1:
                r = abs(delta * ell) if isfinite(delta) else abs(x[k] * ell - z[k] * ell)
            elif isfinite(delta):
                r = abs(delta / ell)
            else:
                r = abs(x[k] / ell - z[k] / ell)
        value = _m5_cost(SQRT5 * r)
        if not isfinite(value):
            return exp(-value)
        adjusted = value - correction
        new_total = total + adjusted
        if new_total > 746.0:
            return 0.0
        correction = new_total - total - adjusted
        total = new_total
    return exp(-total)


def _sum_count_loglik(values):
    """Allow a negative total outside float64 range to reduce to -inf."""
    if np.max(values, initial=0) <= 0:
        with np.errstate(over='ignore'):
            return np.sum(values)
    return np.sum(values)


def _zi_logpmf(y, base, logit):
    """Add the structural-zero mass only at zero observations."""
    y, base, logit = np.broadcast_arrays(y, base, np.asarray(logit, dtype=float))
    weighted = np.asarray(-np.logaddexp(0., logit) + base)
    zero = y == 0
    weighted[zero] = np.logaddexp(-np.logaddexp(0., -logit[zero]), weighted[zero])
    return weighted


def _zip_logpmf(y, log_rate, logit):
    observed = np.asarray(y)
    y, log_rate = np.broadcast_arrays(observed, np.asarray(log_rate, dtype=float))
    with np.errstate(over='ignore'):
        base = np.asarray(-np.exp(log_rate))
    positive = (y != 0) & np.isfinite(base)
    if observed.shape == y.shape:
        log_factorial = gammaln(y[positive] + 1.)
    else:
        log_factorial = np.broadcast_to(gammaln(observed + 1.), y.shape)[positive]
    base[positive] += y[positive] * log_rate[positive] - log_factorial
    return _zi_logpmf(y, base, logit)


def _nb_direct(y, log_mean, log_disp, log_factorial):
    size = np.exp(-log_disp)
    a = log_mean + log_disp
    softplus = np.logaddexp(0., a)
    return (gammaln(y + size) - gammaln(size) - log_factorial
            + y * a - (y + size) * softplus)


def _nb_size_penalty(log_mean, log_disp, a):
    """Compute size * log(1 + exp(a)) even when size overflows."""
    low = a <= 0
    with np.errstate(over='ignore', under='ignore'):
        scale = np.exp(.5 * np.where(low, log_mean, -log_disp))
        weight = np.logaddexp(0., a)
        z = np.exp(a[low])
        weight[low] = np.divide(np.log1p(z), z, out=np.ones_like(z), where=z != 0)
        return (scale * weight) * scale


def _nb_gamma_correction(increment, log_increment, log_base):
    """logGamma(base+h) - logGamma(base) - h*log(base), for base >= 1024.

    Expand ((1+t)*log1p(t)-t)/t near zero and difference the first two
    Stirling corrections directly to retain precision when h/base is small.
    """
    reciprocal = np.exp(-log_base)
    ratio = np.exp(log_increment - log_base)
    log_ratio = np.log1p(ratio)
    small = ratio <= .01
    t = ratio[small]
    coefficients = (.5, -1/6, 1/12, -1/20, 1/30, -1/42, 1/56)
    quotient = np.empty_like(ratio)
    quotient[small] = t * np.polynomial.polynomial.polyval(t, coefficients)
    quotient[~small] = (1 + 1/ratio[~small]) * log_ratio[~small] - 1
    return (increment * quotient - .5 * log_ratio + reciprocal/12 * np.expm1(-log_ratio)
            - reciprocal**3/360 * np.expm1(-3 * log_ratio))


def _nb_tail(y, log_mean, log_disp, log_factorial):
    """Use a large size or count as the gamma-ratio base. With both small,
    shift the beta coefficient by one so size may underflow to zero.
    """
    a = log_mean + log_disp
    result = -_nb_size_penalty(log_mean, log_disp, a)
    large_size = log_disp <= -np.log(1024.)
    large = (y > 0) & large_size
    if np.any(large):
        count, disp, x = y[large], log_disp[large], a[large]
        log_scaled_mean = np.where(x <= 0, log_mean[large] - np.logaddexp(0., x),
                                   -disp - np.logaddexp(0., -x))
        result[large] += (_nb_gamma_correction(count, np.log(count), -disp) + count * log_scaled_mean
                          - log_factorial[large])
    small = (y > 0) & ~large_size
    if np.any(small):
        count, disp = y[small], log_disp[small]
        size = np.exp(-disp)
        log_count = np.log(count)
        coefficient = -disp - log_count
        high = count >= 1024
        if np.any(high):
            n, log_y = size[high], log_count[high]
            correction = _nb_gamma_correction(n, -disp[high], log_y)
            coefficient[high] += n * log_y + correction - gammaln(1 + n)
        if np.any(~high):
            y_low, n_low = count[~high], size[~high]
            coefficient[~high] -= np.log(y_low + n_low) + betaln(y_low, 1 + n_low)
        result[small] += coefficient - count * np.logaddexp(0., -a[small])
    return result


def _nb_logpmf(y, log_mean, log_disp):
    """Use the direct formula on ordinary inputs and on whole invalid batches."""
    observed = np.asarray(y, dtype=float)
    y, log_mean, log_disp = np.broadcast_arrays(observed, np.asarray(log_mean, dtype=float),
                                                np.asarray(log_disp, dtype=float))
    log_factorial = gammaln(observed + 1.)
    ordinary = (y <= 100) & (np.abs(log_mean) <= 20) & (np.abs(log_disp) <= np.log(1024.))
    if (np.all(ordinary)
            or not np.all(np.isfinite(log_mean)) or not np.all(np.isfinite(log_disp))
            or not np.all(np.isfinite(observed) & (observed >= 0) & (observed == np.floor(observed)))):
        return _nb_direct(y, log_mean, log_disp, log_factorial)
    log_factorial = np.broadcast_to(log_factorial, y.shape)
    result = np.empty(y.shape)
    if np.any(ordinary):
        result[ordinary] = _nb_direct(y[ordinary], log_mean[ordinary], log_disp[ordinary],
                                      log_factorial[ordinary])
    tail = ~ordinary
    result[tail] = _nb_tail(y[tail], log_mean[tail], log_disp[tail], log_factorial[tail])
    return result
