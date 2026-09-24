from typing import NamedTuple

import interpax as ix
import jax
import jax.lax as lax
import jax.numpy as jnp


# Plasma domain data structure
class PlasmaDomain(NamedTuple):
    mask: jax.Array
    psi_axis: float
    psi_boundary: float
    opoint: jax.Array
    xpoint: jax.Array
    limited: bool
    valid: bool


@jax.jit
def find_critical_points(R, Z, psi):
    """
    Calculate the critical (O-,X-) points

    Arguments:
    ----------
    psi: jax.Array of size (nx,ny)
            Total Psi (plasma + metal)
    Returns:
    --------
    oo: jax.Array of size (critsize,3)
        O-Points in an array with static size
        Each row has (R_o, Z_o, Psi_o)
    xx: jax.Array of size (critsize,3)
        O-Points in an array with static size
        Each row has (R_x, Z_x, Psi_x)

    critsize is needed to ensure that the output
    of the function is always the same size so that
    JAX can trace the function. This means that not
    all the values in the array are physical, and
    we only use the top few as needed.
    """

    dR = R[1, 0] - R[0, 0]
    dZ = Z[0, 1] - Z[0, 0]
    r1d = R[:, 0]
    z1d = Z[0, :]
    f_psi = ix.Interpolator2D(r1d, z1d, psi, method="linear")

    Bp2 = jnp.zeros_like(psi)
    psiR = Bp2.copy()
    psiZ = Bp2.copy()
    psiR = psiR.at[1:-1, 1:-1].set(0.5 * (psi[2:, 1:-1] - psi[:-2, 1:-1]) / dR)
    psiZ = psiZ.at[1:-1, 1:-1].set(0.5 * (psi[1:-1, 2:] - psi[1:-1, :-2]) / dZ)

    Bp2 = Bp2.at[:, :].set((psiR**2 + psiZ**2))

    nx, ny = Bp2.shape
    # start off by finding coarse values of Bp2 closest to 0.0 as in Ben Dudsons's routine
    A = Bp2
    A2 = jnp.zeros_like(A)

    A2 = A2.at[1:-1, 1:-1].set(
        jnp.where(
            (A[1:-1, 1:-1] < A[:-2, 1:-1])
            & (A[1:-1, 1:-1] < A[2:, 1:-1])
            & (A[1:-1, 1:-1] < A[1:-1:, :-2])
            & (A[1:-1, 1:-1] < A[1:-1:, 2:])
            & (A[1:-1, 1:-1] < A[2:, 2:])
            & (A[1:-1, 1:-1] < A[2:, :-2])
            & (A[1:-1, 1:-1] < A[:-2, 2:])
            & (A[1:-1, 1:-1] < A[:-2, :-2]),
            1,
            0,
        )
    )

    ir, iz = jnp.nonzero(A2, size=min(nx, ny) // 2)

    @jax.jit
    def _calc_point(i, j):
        fR, fZ = psiR[i, j], psiZ[i, j]
        fRR = (psi[i + 1, j] - 2 * psi[i, j] + psi[i - 1, j]) / dR**2
        fZZ = (psi[i, j + 1] - 2 * psi[i, j] + psi[i, j - 1]) / dZ**2
        fRZ = (
            0.5
            * (
                psi[i + 1, j + 1]
                + psi[i - 1, j - 1]
                - psi[i - 1, j + 1]
                - psi[i + 1, j - 1]
            )
            / (dR * dZ)
        )
        det = fRR * fZZ - 0.25 * fRZ**2
        delta_R = -(fR * fZZ - 0.5 * fRZ * fZ) / det
        delta_Z = -(fZ * fRR - 0.5 * fRZ * fR) / det

        return det, delta_R, delta_Z

    _calc_point_vmap = jax.vmap(_calc_point, in_axes=(0, 0))

    det, deltaR, deltaZ = _calc_point_vmap(ir, iz)
    est_psi = psi[ir, iz] + 0.5 * (psiR[ir, iz] * deltaR + psiZ[ir, iz] * deltaZ)
    est_R, est_Z = R[ir, iz] + deltaR, Z[ir, iz] + deltaZ
    optmsk = jnp.where(
        (jnp.abs(deltaR) < 1.5 * dR)
        & (jnp.abs(deltaZ) < 1.5 * dZ)
        & (det > 0.0)
        & (ir > 0),
        1,
        -1e4,
    )
    xptmsk = jnp.where(
        (jnp.abs(deltaR) < 1.5 * dR)
        & (jnp.abs(deltaZ) < 1.5 * dZ)
        & (det <= 0.0)
        & (ir > 0),
        1,
        -1e4,
    )

    opoints = jnp.vstack((optmsk * est_R, optmsk * est_Z, optmsk * est_psi)).T
    xpoints = jnp.vstack((xptmsk * est_R, xptmsk * est_Z, xptmsk * est_psi)).T

    # Find primary O-point by sorting by distance from middle of domain
    Rmid = 0.5 * (R[-1, 0] + R[0, 0])
    Zmid = 0.5 * (Z[0, -1] + Z[0, 0])
    Dmid = (opoints[:, 0] - Rmid) ** 2 + (opoints[:, 1] - Zmid) ** 2
    isort = jnp.argsort(Dmid)

    opoints = opoints[isort, :]

    def _check_xpoint(xpt):
        [r0, z0, psi0] = opoints[0, :]
        [rx, zx, psix] = xpt
        rl = jnp.linspace(r0, rx, 31)
        zl = jnp.linspace(z0, zx, 31)
        fpsil = f_psi(rl, zl)
        psil = jnp.sign(psix - psi0) * fpsil
        psimax = jnp.amax(psil)
        idmin = jnp.argmin(psil)
        xcheck = (psimax - psil[-1]) / (psimax - psil[0]) < 0.001
        ocheck = ((rl[idmin] - r0) ** 2 + (zl[idmin] - z0) ** 2) < 1e-4

        return jnp.logical_and(xcheck, ocheck)

    # Check xpoints to ensure they are valid using monotinicity principle
    _check_xpoint_vmap = jax.vmap(_check_xpoint)
    xocheck = _check_xpoint_vmap(xpoints)
    xptfilt = jnp.where(xocheck, 1, 1e15)
    xpoints = xpoints.at[:, 2].set(xpoints[:, 2] * xptfilt)

    # Sort X-points by distance to primary O-point in psi space
    psi_axis = opoints[0, 2]
    Daxis = (xpoints[:, 2] - psi_axis) ** 2
    xsort = jnp.argsort(Daxis)

    xpoints = xpoints[xsort, :]

    return opoints, xpoints


def bitmask_region_growing(psin, seed_i, seed_j, threshold=1.0, max_iters=1000):
    nx, ny = psin.shape
    mask = jnp.zeros_like(psin, dtype=bool)
    mask = mask.at[seed_i, seed_j].set(True)

    def cond_fn(state):
        mask, prev_mask, iter_count = state
        return jnp.any(mask != prev_mask) & (iter_count < max_iters)

    def body_fn(state):
        mask, prev_mask, iter_count = state
        up = jnp.pad(mask[:-1, :], ((1, 0), (0, 0)))
        down = jnp.pad(mask[1:, :], ((0, 1), (0, 0)))
        left = jnp.pad(mask[:, :-1], ((0, 0), (1, 0)))
        right = jnp.pad(mask[:, 1:], ((0, 0), (0, 1)))
        neighbors = up | down | left | right
        new_mask = (psin < threshold) & neighbors
        updated_mask = mask | new_mask
        return updated_mask, mask, iter_count + 1

    final_mask, _, _ = lax.while_loop(
        cond_fn, body_fn, (mask, jnp.zeros_like(psin, dtype=bool), 0)
    )
    return final_mask


@jax.jit
def topology_mask(R, Z, psi, opoint, xpoint):
    nx, ny = psi.shape
    mask = jnp.zeros_like(psi)

    Ro, Zo, psi_axis = opoint[0]
    _, _, psi_bndry = xpoint[0]

    psin = (psi - psi_axis) / (psi_bndry - psi_axis)

    # Block X-point regions
    rx = jnp.array([pt[0] for pt in xpoint])
    zx = jnp.array([pt[1] for pt in xpoint])
    ix = jnp.argmin(jnp.abs(R[:, 0][:, None] - rx[None, :]), axis=0)
    jx = jnp.argmin(jnp.abs(Z[0, :][None, :] - zx[:, None]), axis=1)

    offsets = jnp.array([-1, 0, 1])
    di, dj = jnp.meshgrid(offsets, offsets, indexing="ij")
    di = di.flatten()
    dj = dj.flatten()

    def block_fn(i0, j0):
        ii = jnp.clip(i0 + di, 0, nx - 1)
        jj = jnp.clip(j0 + dj, 0, ny - 1)
        return ii, jj

    block_vmap = jax.jit(jax.vmap(lambda i0, j0: block_fn(i0, j0), in_axes=(0, 0)))
    iis, jjs = block_vmap(ix, jx)
    mask = mask.at[iis, jjs].set(2)

    # Seed point for flood-fill
    rind = jnp.argmin(jnp.abs(R[:, 0] - Ro))
    zind = jnp.argmin(jnp.abs(Z[0, :] - Zo))

    # Bitmask flood-fill
    core_mask = bitmask_region_growing(psin, rind, zind)

    # Apply core mask to current mask
    mask = jnp.where(core_mask, 1, mask)

    # Vectorized revisit of X-point regions
    def revisit_fn(i0, j0):
        ii = jnp.clip(i0 + di, 0, nx - 1)
        jj = jnp.clip(j0 + dj, 0, ny - 1)
        psin_vals = psin[ii, jj]
        new_vals = jnp.where(psin_vals < 1.0, 1, 0)
        return ii, jj, new_vals

    revisit_vmap = jax.jit(jax.vmap(lambda i0, j0: revisit_fn(i0, j0), in_axes=(0, 0)))
    iis, jjs, vals = revisit_vmap(ix, jx)
    mask = mask.at[iis, jjs].set(vals)

    return mask == 1


@jax.jit
def region_grow(allowed, seed_i, seed_j, max_iters=1000):
    """
    Connected-component flood fill within the boolean mask 'allowed'.
    """

    frontier = jnp.zeros_like(allowed, dtype=bool)
    frontier = frontier.at[seed_i, seed_j].set(True)
    frontier = frontier & allowed

    visited = frontier

    def cond_fn(state):
        frontier, visited, it = state
        return jnp.any(frontier) & (it < max_iters)

    def body_fn(state):
        frontier, visited, it = state

        up = jnp.pad(frontier[:-1, :], ((1, 0), (0, 0)))
        down = jnp.pad(frontier[1:, :], ((0, 1), (0, 0)))
        left = jnp.pad(frontier[:, :-1], ((0, 0), (1, 0)))
        right = jnp.pad(frontier[:, 1:], ((0, 0), (0, 1)))

        nbrs = up | down | left | right

        new_frontier = nbrs & allowed & (~visited)
        visited = visited | new_frontier

        return new_frontier, visited, it + 1

    _, visited, _ = lax.while_loop(
        cond_fn,
        body_fn,
        (frontier, visited, 0),
    )

    return visited


@jax.jit
def topology_mask1(R, Z, psi, opoint, xpoint):
    """
    Parameters
    ----------
    opoint : array (n_opoints, 3)
    xpoint : array (n_xpoints, 3)

    Returns
    -------
    bool[nx, ny]
    """

    nx, ny = psi.shape

    Ro, Zo, psi_axis = opoint[0]
    psi_bndry = xpoint[0, 2]

    psin = (psi - psi_axis) / (psi_bndry - psi_axis)

    # ----------------------------------------------------------
    # Build blocked X-point neighbourhood mask
    # ----------------------------------------------------------

    rx = xpoint[:, 0]
    zx = xpoint[:, 1]

    ix = jnp.argmin(
        jnp.abs(R[:, 0][:, None] - rx[None, :]),
        axis=0,
    )

    jx = jnp.argmin(
        jnp.abs(Z[0, :][None, :] - zx[:, None]),
        axis=1,
    )

    offsets = jnp.array([-1, 0, 1])

    di, dj = jnp.meshgrid(offsets, offsets, indexing="ij")
    di = di.ravel()
    dj = dj.ravel()

    ii = jnp.clip(ix[:, None] + di[None, :], 0, nx - 1)
    jj = jnp.clip(jx[:, None] + dj[None, :], 0, ny - 1)

    blocked = jnp.zeros((nx, ny), dtype=bool)
    blocked = blocked.at[ii, jj].set(True)

    # ----------------------------------------------------------
    # O-point seed
    # ----------------------------------------------------------

    rind = jnp.argmin(jnp.abs(R[:, 0] - Ro))
    zind = jnp.argmin(jnp.abs(Z[0, :] - Zo))

    # Original criterion:
    # (psin < 1) and not inside X-point patch
    allowed = (psin < 1.0) & (~blocked)

    core_mask = region_grow(
        allowed,
        rind,
        zind,
        max_iters=nx + ny,
    )

    # ----------------------------------------------------------
    # Restore X-point regions
    # Equivalent to the final loop in original code
    # ----------------------------------------------------------

    final_mask = core_mask

    patch_psin = psin[ii, jj]
    patch_vals = core_mask[ii, jj]

    restored = patch_vals & (patch_psin < 1.0)

    final_mask = final_mask.at[ii, jj].set(restored)

    return final_mask


@jax.jit
def geom_mask(R, Z, opoint, xpoint):

    Ro, Zo = opoint[0, :2]
    Rx, Zx = xpoint[0, :2]

    side = (Ro - Rx) * (R - Rx) + (Zo - Zx) * (Z - Zx)

    return side > 0


@jax.jit
def core_mask_diverted(
    R,
    Z,
    psi,
    opoints,
    xpoints,
):

    mask = topology_mask(
        R,
        Z,
        psi,
        opoints,
        xpoints,
    )

    mask = mask & geom_mask(
        R,
        Z,
        opoints,
        xpoints,
    )

    close_double_null = (
        jnp.abs((xpoints[0, 2] - xpoints[1, 2]) / (opoints[0, 2] - xpoints[0, 2])) < 0.1
    )

    mask = lax.cond(
        close_double_null,
        lambda m: m
        & geom_mask(
            R,
            Z,
            opoints,
            xpoints[1:],
        ),
        lambda m: m,
        mask,
    )

    return mask


@jax.jit
def build_plasma_domain(R, Z, limiter, psi):

    opts, xpts = find_critical_points(R, Z, psi)

    valid = opts[0, 2] > -1e2

    def _valid_branch(_):

        diverted_mask = core_mask_diverted(R, Z, psi, opts, xpts)

        psib = xpts[0, 2]

        dmask_inside_limiter = diverted_mask * limiter.mask_inside_limiter

        psi_lim, limiter_mask, flag_limiter = limiter.core_mask_limiter(
            R,
            Z,
            psi,
            psib,
            dmask_inside_limiter,
        )

        limited = jnp.sum(limiter_mask * limiter.mask_inside_limiter) > 0

        plasma_mask = jnp.where(
            limited,
            limiter_mask,
            dmask_inside_limiter,
        )

        psi_boundary = jnp.where(
            limited,
            psi_lim,
            psib,
        )

        return PlasmaDomain(
            opoint=opts[0],
            xpoint=xpts[0],
            psi_axis=opts[0, 2],
            psi_boundary=psi_boundary,
            mask=plasma_mask,
            limited=flag_limiter,
            valid=True,
        )

    def _invalid_branch(_):
        return PlasmaDomain(
            opoint=opts[0],
            xpoint=xpts[0],
            psi_axis=-jnp.inf,
            psi_boundary=jnp.inf,
            mask=jnp.zeros_like(psi),
            limited=False,
            valid=False,
        )

    return jax.lax.cond(
        valid,
        _valid_branch,
        _invalid_branch,
        operand=None,
    )


@jax.jit
def _ray_endpoint(
    r0,
    z0,
    theta,
    Rmin,
    Rmax,
    Zmin,
    Zmax,
):
    """
    Intersection of a ray with the rectangular computational domain.
    """

    ct = jnp.cos(theta)
    st = jnp.sin(theta)

    huge = 1e30

    tR = jnp.where(
        jnp.abs(ct) > 1e-12,
        jnp.where(
            ct > 0.0,
            (Rmax - r0) / ct,
            (Rmin - r0) / ct,
        ),
        huge,
    )

    tZ = jnp.where(
        jnp.abs(st) > 1e-12,
        jnp.where(
            st > 0.0,
            (Zmax - z0) / st,
            (Zmin - z0) / st,
        ),
        huge,
    )

    tmax = jnp.minimum(tR, tZ)

    return (
        r0 + tmax * ct,
        z0 + tmax * st,
    )


@jax.jit
def _bisection_crossing(
    r0,
    z0,
    r1,
    z1,
    psi_b,
    fpsi,
    niter=25,
):
    """
    Find psi(r,z)=psi_b along a ray using bisection.
    """

    def g(s):
        r = r0 + s * (r1 - r0)
        z = z0 + s * (z1 - z0)
        return fpsi(r, z) - psi_b

    def body(_, state):

        slo, shi = state

        smid = 0.5 * (slo + shi)

        flo = g(slo)
        fmid = g(smid)

        same_sign = flo * fmid > 0.0

        slo = jnp.where(same_sign, smid, slo)
        shi = jnp.where(same_sign, shi, smid)

        return (slo, shi)

    slo, shi = lax.fori_loop(
        0,
        niter,
        body,
        (0.0, 1.0),
    )

    s = 0.5 * (slo + shi)

    return (
        r0 + s * (r1 - r0),
        z0 + s * (z1 - z0),
    )


def find_separatrix(
    R,
    Z,
    limiter,
    psi,
    ntheta=128,
):
    """
    Calculate separatrix contour.

    Parameters
    ----------
    R,Z : grid
    psi : total flux
    ntheta : number of poloidal angles

    Returns
    -------
    [Rsep,Zsep] : (ntheta,2)
    """

    # ---------------------------------------------------------
    # Plasma topology
    # ---------------------------------------------------------

    domain = build_plasma_domain(R, Z, limiter, psi)

    psi_axis = domain.psi_axis
    psi_b = domain.psi_boundary

    r0, z0 = domain.opoint[:2]

    # ---------------------------------------------------------
    # Normalised flux gives better numerical conditioning
    # ---------------------------------------------------------

    psin = (psi - psi_axis) / (psi_b - psi_axis)

    fpsi = ix.Interpolator2D(
        R[:, 0],
        Z[0, :],
        psin,
    )

    # ---------------------------------------------------------
    # Domain limits
    # ---------------------------------------------------------

    Rmin = R[0, 0]
    Rmax = R[-1, 0]

    Zmin = Z[0, 0]
    Zmax = Z[0, -1]

    # ---------------------------------------------------------
    # Poloidal angles
    # ---------------------------------------------------------

    theta = jnp.linspace(
        0.0,
        2.0 * jnp.pi,
        ntheta,
        endpoint=False,
    )

    # ---------------------------------------------------------
    # Solve one angle
    # ---------------------------------------------------------

    def solve_one(th):

        r1, z1 = _ray_endpoint(
            r0,
            z0,
            th,
            Rmin,
            Rmax,
            Zmin,
            Zmax,
        )

        return _bisection_crossing(
            r0,
            z0,
            r1,
            z1,
            1.0,  # psin=1 separatrix
            fpsi,
        )

    Rsep, Zsep = jax.vmap(solve_one)(theta)

    return jnp.column_stack((Rsep, Zsep))
