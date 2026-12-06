"""3D kinematic rupture on a vertical strike-slip fault in a uniform half-space: velocity-stress staggered grid, second order.
Set-up after Aagaard and Heaton (2004, BSSA 94, 2064-2078), uniform half-space with uniform slip.

Only y >= 0 is gridded (x along strike, y fault-normal, z down).  For strike slip on y = 0 between identical solids u_x and u_z
are odd in y and u_y is even, so on y = 0+:  v_x = (slip rate)/2, v_z = 0, sigma_yy = 0.  z = 0 is a free surface (sigma_zz = 0
on the plane, sigma_xz and sigma_yz imaged as odd).  The other five faces have an absorbing sponge.  y is stretched: fine next
to the fault, growing geometrically to a cap.

Units: km, s, km/s for the medium; particle velocity in m/s, displacement in m.

Grid (i, j, k) along (x, y, z):
  vx (i, j, k)          vy (i+1/2, j+1/2, k)      vz (i+1/2, j, k+1/2)
  sxx, syy, szz (i+1/2, j, k)    sxy (i, j+1/2, k)    sxz (i, j, k+1/2)    syz (i+1/2, j+1/2, k+1/2)
"""

import numpy as np, numba as nb

F = np.float32


@nb.njit(parallel=True, fastmath=True, cache=True)
def step_v(vx, vy, vz, sxx, syy, szz, sxy, sxz, syz, rx, rz, ryn, ryh, irho):
    nx, ny, nz = vx.shape
    for i in nb.prange(1, nx - 1):
        for j in range(0, ny - 1):
            for k in range(0, nz - 1):
                if j > 0:
                    dzx = 2 * sxz[i, j, 0] * rz if k == 0 else (sxz[i, j, k] - sxz[i, j, k - 1]) * rz
                    vx[i, j, k] += irho * (
                        (sxx[i, j, k] - sxx[i - 1, j, k]) * rx
                        + (sxy[i, j, k] - sxy[i, j - 1, k]) * ryn[j]
                        + dzx
                    )
                    vz[i, j, k] += irho * (
                        (sxz[i + 1, j, k] - sxz[i, j, k]) * rx
                        + (syz[i, j, k] - syz[i, j - 1, k]) * ryn[j]
                        + (szz[i, j, k + 1] - szz[i, j, k]) * rz
                    )
                dzy = 2 * syz[i, j, 0] * rz if k == 0 else (syz[i, j, k] - syz[i, j, k - 1]) * rz
                vy[i, j, k] += irho * (
                    (sxy[i + 1, j, k] - sxy[i, j, k]) * rx
                    + (syy[i, j + 1, k] - syy[i, j, k]) * ryh[j]
                    + dzy
                )
    return 0


@nb.njit(parallel=True, fastmath=True, cache=True)
def step_s(vx, vy, vz, sxx, syy, szz, sxy, sxz, syz, rx, rz, ryn, ryh, lam, mu, dmx, dmy, dmz):
    nx, ny, nz = vx.shape
    l2m = lam + 2 * mu
    nu_ = lam / l2m
    E = mu * (3 * lam + 2 * mu) / (lam + mu)
    for i in nb.prange(1, nx - 1):
        for j in range(0, ny - 1):
            for k in range(0, nz - 1):
                exx = (vx[i + 1, j, k] - vx[i, j, k]) * rx
                if j == 0 and k == 0:
                    sxx[i, j, k] += E * exx
                elif j == 0:  # sigma_yy = 0 on the fault plane; v_z = 0 there
                    eyy = -nu_ * exx
                    sxx[i, j, k] += l2m * exx + lam * eyy
                    szz[i, j, k] += lam * (exx + eyy)
                elif k == 0:  # free surface: sigma_zz = 0
                    eyy = (vy[i, j, k] - vy[i, j - 1, k]) * ryn[j]
                    ezz = -nu_ * (exx + eyy)
                    sxx[i, j, k] += l2m * exx + lam * (eyy + ezz)
                    syy[i, j, k] += l2m * eyy + lam * (exx + ezz)
                else:
                    eyy = (vy[i, j, k] - vy[i, j - 1, k]) * ryn[j]
                    ezz = (vz[i, j, k] - vz[i, j, k - 1]) * rz
                    tr = lam * (exx + eyy + ezz)
                    sxx[i, j, k] += tr + 2 * mu * exx
                    syy[i, j, k] += tr + 2 * mu * eyy
                    szz[i, j, k] += tr + 2 * mu * ezz
                sxy[i, j, k] += mu * (
                    (vx[i, j + 1, k] - vx[i, j, k]) * ryh[j] + (vy[i, j, k] - vy[i - 1, j, k]) * rx
                )
                sxz[i, j, k] += mu * (
                    (vx[i, j, k + 1] - vx[i, j, k]) * rz + (vz[i, j, k] - vz[i - 1, j, k]) * rx
                )
                syz[i, j, k] += mu * (
                    (vy[i, j, k + 1] - vy[i, j, k]) * rz + (vz[i, j + 1, k] - vz[i, j, k]) * ryh[j]
                )
    for i in nb.prange(nx):
        for j in range(ny):
            dxy = dmx[i] * dmy[j]
            for k in range(nz):
                d = dxy * dmz[k]
                if d < 1.0:
                    vx[i, j, k] *= d
                    vy[i, j, k] *= d
                    vz[i, j, k] *= d
                    sxx[i, j, k] *= d
                    syy[i, j, k] *= d
                    szz[i, j, k] *= d
                    sxy[i, j, k] *= d
                    sxz[i, j, k] *= d
                    syz[i, j, k] *= d
    return 0
