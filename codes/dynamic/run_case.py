"""2-D slip-weakening rupture with TPV24/25 time-weakening nucleation.
Run a named case from cases.json, or use paper for all four and the Figure 5 curves.
Benchmark: https://strike.scec.org/cvws/download/TPV24_25_Description_v07.pdf
"""

from pathlib import Path
import argparse
import json
import os
import tempfile
import numpy as np
import numba as nb
import time

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "tpv24"


CP = np.sqrt(3.0)
MU = 1.0
RHO = 1.0
LAM = RHO * CP**2 - 2 * MU
L2M = LAM + 2 * MU
NU = 0.25


def Lc(S):
    return (1 + S) ** 2 / (np.pi * (1 - NU))


@nb.njit(parallel=True, fastmath=True, cache=True)
def step_v(vx, vy, vxm, sxx, syy, sxy, sxxm, T, jf, dtdx, dtdy):
    nx, ny = vx.shape
    for i in nb.prange(1, nx - 1):
        for j in range(1, ny - 1):
            if j != jf:
                vx[i, j] += (sxx[i, j] - sxx[i - 1, j]) * dtdx + (sxy[i, j] - sxy[i, j - 1]) * dtdy
        for j in range(0, ny - 1):
            vy[i, j] += (sxy[i + 1, j] - sxy[i, j]) * dtdx + (syy[i, j + 1] - syy[i, j]) * dtdy
        vx[i, jf] += (sxx[i, jf] - sxx[i - 1, jf]) * dtdx + 2 * (sxy[i, jf] - T[i]) * dtdy
        vxm[i] += (sxxm[i] - sxxm[i - 1]) * dtdx + 2 * (T[i] - sxy[i, jf - 1]) * dtdy


@nb.njit(parallel=True, fastmath=True, cache=True)
def step_s(vx, vy, vxm, sxx, syy, szz, sxy, sxxm, szzm, jf, dtdx, dtdy, lam, mu):
    nx, ny = vx.shape
    l2m = lam + 2 * mu
    for i in nb.prange(1, nx - 1):
        for j in range(1, ny - 1):
            if j != jf:
                exx = (vx[i + 1, j] - vx[i, j]) * dtdx
                eyy = (vy[i, j] - vy[i, j - 1]) * dtdy
                sxx[i, j] += l2m * exx + lam * eyy
                syy[i, j] += lam * exx + l2m * eyy
                szz[i, j] += lam * (exx + eyy)
        for j in range(0, ny - 1):
            if j == jf - 1:
                sxy[i, j] += mu * ((vxm[i] - vx[i, j]) * dtdy + (vy[i, j] - vy[i - 1, j]) * dtdx)
            else:
                sxy[i, j] += mu * ((vx[i, j + 1] - vx[i, j]) * dtdy + (vy[i, j] - vy[i - 1, j]) * dtdx)
        # fault row: syy continuous, sxx and szz one-sided
        exp_ = (vx[i + 1, jf] - vx[i, jf]) * dtdx
        exm = (vxm[i + 1] - vxm[i]) * dtdx
        eyc = (vy[i, jf] - vy[i, jf - 1]) * dtdy
        dsyy = lam * 0.5 * (exp_ + exm) + l2m * eyc
        syy[i, jf] += dsyy
        eyp = (dsyy - lam * exp_) / l2m
        eym = (dsyy - lam * exm) / l2m
        sxx[i, jf] += l2m * exp_ + lam * eyp
        szz[i, jf] += lam * (exp_ + eyp)
        sxxm[i] += l2m * exm + lam * eym
        szzm[i] += lam * (exm + eym)


@nb.njit(parallel=True, fastmath=True, cache=True)
def plastic(sxx, syy, szz, sxy, r, gp, jf, s0xx, s0yy, s0zz, s0xy, sinphi, ccos, decay, mu, j0, j1):
    """Drucker-Prager viscoplastic return between rows j0 and j1 (fault row excluded)"""
    nx, ny = sxx.shape
    for i in nb.prange(1, nx - 2):
        for j in range(j0, j1):
            r[i, j] = 1.0
            if j == jf:
                continue
            txx = s0xx + sxx[i, j]
            tyy = s0yy + syy[i, j]
            tzz = s0zz + szz[i, j]
            txy = s0xy + 0.25 * (sxy[i, j] + sxy[i + 1, j] + sxy[i, j - 1] + sxy[i + 1, j - 1])
            sm = (txx + tyy + tzz) / 3.0
            dxx = txx - sm
            dyy = tyy - sm
            dzz = tzz - sm
            tb = np.sqrt(0.5 * (dxx * dxx + dyy * dyy + dzz * dzz) + txy * txy)
            Y = ccos - sm * sinphi
            if Y < 0.0:
                Y = 0.0
            if tb > Y:
                rr = Y / tb + (1.0 - Y / tb) * decay
                r[i, j] = rr
                gp[i, j] += (1.0 - rr) * tb / mu
                sxx[i, j] = sm + rr * dxx - s0xx
                syy[i, j] = sm + rr * dyy - s0yy
                szz[i, j] = sm + rr * dzz - s0zz
    for i in nb.prange(2, nx - 2):
        for j in range(j0, j1 - 1):
            rr = 0.25 * (r[i - 1, j] + r[i, j] + r[i - 1, j + 1] + r[i, j + 1])
            if rr < 1.0:
                sxy[i, j] = rr * (s0xy + sxy[i, j]) - s0xy


@nb.njit(parallel=True, fastmath=True, cache=True)
def plastic_mc(sxx, syy, sxy, r, gp, jf, s0xx, s0yy, s0xy, sinphi, ccos, decay, mu, j0, j1):
    """Mohr-Coulomb viscoplastic return in the plane (Bolotskaya and Ampuero, 2026, Eqs 12-14):
    tmax = sqrt(sxy^2 + ((sxx - syy)/2)^2) <= Y = c cos(phi) - sm sin(phi),  sm = (sxx + syy)/2 (compression negative).
    The in-plane deviatoric stress is scaled; the mean stress is kept."""
    nx, ny = sxx.shape
    for i in nb.prange(1, nx - 2):
        for j in range(j0, j1):
            r[i, j] = 1.0
            if j == jf:
                continue
            txx = s0xx + sxx[i, j]
            tyy = s0yy + syy[i, j]
            txy = s0xy + 0.25 * (sxy[i, j] + sxy[i + 1, j] + sxy[i, j - 1] + sxy[i + 1, j - 1])
            sm = 0.5 * (txx + tyy)
            dd = 0.5 * (txx - tyy)
            tb = np.sqrt(dd * dd + txy * txy)
            Y = ccos - sm * sinphi
            if Y < 0.0:
                Y = 0.0
            if tb > Y:
                rr = Y / tb + (1.0 - Y / tb) * decay
                r[i, j] = rr
                gp[i, j] += (1.0 - rr) * tb / mu
                sxx[i, j] = sm + rr * dd - s0xx
                syy[i, j] = sm - rr * dd - s0yy
    for i in nb.prange(2, nx - 2):
        for j in range(j0, j1 - 1):
            rr = 0.25 * (r[i - 1, j] + r[i, j] + r[i - 1, j + 1] + r[i, j + 1])
            if rr < 1.0:
                sxy[i, j] = rr * (s0xy + sxy[i, j]) - s0xy


@nb.njit(parallel=True, fastmath=True, cache=True)
def damp_all(vx, vy, sxx, syy, szz, sxy, d):
    nx, ny = vx.shape
    for i in nb.prange(nx):
        for j in range(ny):
            q = d[i, j]
            if q < 1.0:
                vx[i, j] *= q
                vy[i, j] *= q
                sxx[i, j] *= q
                syy[i, j] *= q
                szz[i, j] *= q
                sxy[i, j] *= q


def forced_onset(r, radius, speed=0.7):
    r = np.abs(np.asarray(r, dtype=float))
    result = np.full_like(r, np.inf)
    inside = r < radius
    u = r[inside] / radius
    result[inside] = (r[inside] + 0.081 * radius * (1 / (1 - u * u) - 1)) / speed
    return result


def run(
    S=2.0,
    n=16,
    xmax=60.0,
    ymax=24.0,
    wsp=4.0,
    t_end=80.0,
    cfl=0.45,
    fs=0.6,
    fd=0.2,
    rnuc=None,
    vnuc=0.7,
    Rn=1.0,
    nucleation="tpv24",
    rise=None,
    plast=False,
    tanphi=0.6,
    coh=0.0,
    Tv=0.1,
    psi_deg=45.0,
    ylines=(0.25, 0.5, 1.0, 2.0, 4.0),
    xseis=(15.0, 20.0, 30.0, 40.0),
    nsave=None,
    xstop=None,
    verbose=True,
    eta_kv=0.0,
    yld="dp",
    CF=None,
    x0_over_Lc=None,
    initial_shear=None,
    fault_half_length=None,
    cp=CP,
    record_fields=None,
):
    """Returns rupture times, slip, slip-rate history, peak |v_x| and |v_y| along the lines y = +-ylines, seismograms
    at xseis on those lines, and the plastic strain field.  psi_deg: angle of the maximum compressive stress to the fault.
    An optional observer record_fields(step, time, vx, vy, slip_rate, fault_row) can sample the live arrays read-only."""
    dx = 1.0 / n
    dy = dx
    sn0 = 1.0 / (fs - fd)
    tau_r = fd * sn0
    tau0 = tau_r + 1.0 / (1.0 + S)
    if plast:
        raise ValueError("This nucleation study uses elastic bulk.")
    if rnuc is None:
        rnuc = 1.3 * Lc(S)
    if rise is None:
        rise = (0.5 * 3464 / 4000) * rnuc
    if rnuc <= 0 or vnuc <= 0 or rise <= 0:
        raise ValueError("Invalid nucleation parameters.")
    if nucleation not in ("tpv24", "original", "overstress"):
        raise ValueError(nucleation)
    cap_max_history = []
    cap_front_history = []
    cap_last_active_time = None
    nx = int(round(2 * (xmax + wsp) / dx)) + 1
    ny = int(round(2 * (ymax + wsp) / dy)) + 1
    i0 = nx // 2
    jf = ny // 2
    x = (np.arange(nx) - i0) * dx
    y = (np.arange(ny) - jf) * dy
    ax = np.abs(x)
    # Local strength-length reference ell_0 = mu Dc0/(tau_p-tau_r) = 1.
    # x0 is a prescribed material parameter, not a prescribed rupture speed.
    x0 = np.inf if x0_over_Lc is None else float(x0_over_Lc) * Lc(S)
    # Static stress may vary along strike in an elastic benchmark.
    tau_fault = tau0 if initial_shear is None else initial_shear(x, dx)
    locked = None if fault_half_length is None else ax >= fault_half_length - dx * 1e-8
    lam = RHO * cp**2 - 2 * MU
    Dc = np.maximum(1.0, ax / x0)
    onset = forced_onset(ax, rnuc, vnuc)
    front_history = []
    weakening_history = []
    dt = cfl * dx / cp
    nt = int(np.ceil(t_end / dt))
    nsave = nsave or max(1, int(round(0.03125 / dt)))
    # initial stress: s0yy = -sn0, s0xy = tau0, s0xx from the angle of the maximum compression, s0zz the mean in-plane
    s0yy = -sn0
    s0xy = tau0
    s0xx = (
        s0yy
        if abs(psi_deg - 45.0) < 1e-9
        else s0yy * (1.0 - 2.0 * s0xy / (s0yy * np.tan(2 * np.radians(psi_deg))))
    )
    s0zz = 0.5 * (s0xx + s0yy)
    phi = np.arctan(tanphi)
    sinphi = np.sin(phi)
    if yld == "mc":  # Mohr-Coulomb in the plane; cohesion from the target closeness to failure
        sm0 = 0.5 * (s0xx + s0yy)
        tb0 = np.sqrt(s0xy**2 + (0.5 * (s0xx - s0yy)) ** 2)
        if CF is not None:
            coh = (tb0 / CF + sm0 * sinphi) / np.cos(phi)
        if coh < 0:
            raise ValueError(
                f"negative cohesion: CF {CF} is above the largest possible value {tb0 / (-sm0 * sinphi):.3f}"
            )
    else:
        sm0 = (s0xx + s0yy + s0zz) / 3
        tb0 = np.sqrt(0.5 * ((s0xx - sm0) ** 2 + (s0yy - sm0) ** 2 + (s0zz - sm0) ** 2) + s0xy**2)
    ccos = coh * np.cos(phi)
    CF = tb0 / (ccos - sm0 * sinphi)
    if verbose:
        print(
            f"    grid {nx} x {ny}, dt {dt:.4f}, {nt} steps; sn0 {sn0:.3f}, tau0 {tau0:.4f}, s0xx {s0xx:.3f}; closeness to failure {CF:.3f}, cohesion {coh:.3f}; plasticity {plast} ({yld})",
            flush=True,
        )
    smax = -3 * cp * np.log(1e-4) / (2 * wsp)

    def prof(d):
        return smax * np.clip(d / wsp, 0, None) ** 2

    damp = np.exp(-(prof(ax - xmax)[:, None] + prof(np.abs(y) - ymax)[None, :]) * dt)
    Z = lambda: np.zeros((nx, ny))
    vx = Z()
    vy = Z()
    sxx = Z()
    syy = Z()
    szz = Z()
    sxy = Z()
    r = np.ones((nx, ny))
    gp = Z()
    vxm = np.zeros(nx)
    sxxm = np.zeros(nx)
    szzm = np.zeros(nx)
    T = np.zeros(nx)
    D = np.zeros(nx)
    trup = np.full(nx, np.nan)
    tdc = np.full(nx, np.nan)
    jl = [jf + int(round(q / dy)) for q in ylines] + [jf - int(round(q / dy)) for q in ylines]
    yl = np.array([(j - jf) * dy for j in jl])
    il = [i0 + int(round(q / dx)) for q in xseis]
    ns = nt // nsave + 2
    seis = np.zeros((len(jl), len(il), 2, ns), np.float32)
    ts = np.zeros(ns)
    Vs = []
    pk = np.zeros((len(jl), 2, nx))
    m = 0
    t0 = time.time()
    t_last = t_end
    jp0 = jf - int(round(ymax / dy))
    jp1 = jf + int(round(ymax / dy))
    decay = np.exp(-dt / Tv)
    Dl = D.copy()
    for it in range(nt):
        t = it * dt
        th = t + 0.5 * dt
        # friction: traction that would stop slip, capped by the strength
        V = vx[:, jf] - vxm
        dsx = np.zeros(nx)
        dsx[1:] = ((sxx[1:, jf] - sxx[:-1, jf]) - (sxxm[1:] - sxxm[:-1])) / dx
        Tlock = 0.5 * (sxy[:, jf] + sxy[:, jf - 1]) + (RHO * dy / (4 * dt)) * (V + dt * dsx / RHO)
        sn = sn0 - np.concatenate(([0.0], 0.5 * (syy[:-1, jf] + syy[1:, jf])))
        sn = np.maximum(sn, 0.0)
        if nucleation == "overstress":
            tw = 1.0
        elif nucleation == "original":
            tw = np.clip((ax - min(vnuc * t, rnuc)) / Rn + 1.0, 0.0, 1.0)
        else:
            tw = np.clip(1.0 - (t - onset) / rise, 0.0, 1.0)
        sw = np.maximum(0.0, 1.0 - D / Dc)
        # A zero deficit proves that removing the nucleation cap at this
        # instant would leave the strength and elastic update unchanged.
        cap_deficit = np.maximum(sw - tw, 0.0)
        active = cap_deficit > 1e-10
        if np.any(active):
            cap_last_active_time = t
        strength = (fd + (fs - fd) * np.minimum(sw, tw)) * sn
        T[:] = np.minimum(Tlock, strength - tau_fault)
        if locked is not None:
            T[locked] = Tlock[locked]
        step_v(vx, vy, vxm, sxx, syy, sxy, sxxm, T, jf, dt / dx, dt / dy)
        Vn = vx[:, jf] - vxm
        neg = Vn < 0.0  # no back slip: lock
        if neg.any():
            avg = 0.5 * (vx[neg, jf] + vxm[neg])
            vx[neg, jf] = avg
            vxm[neg] = avg
            Vn[neg] = 0.0
        D += Vn * dt
        new = np.isnan(trup) & (Vn > 1e-3)
        trup[new] = th
        newc = np.isnan(tdc) & (D >= Dc)
        tdc[newc] = th + dt
        step_s(vx, vy, vxm, sxx, syy, szz, sxy, sxxm, szzm, jf, dt / dx, dt / dy, lam, MU)
        if plast and yld == "mc":
            plastic_mc(sxx, syy, sxy, r, gp, jf, s0xx, s0yy, s0xy, sinphi, ccos, decay, MU, jp0, jp1)
        elif plast:
            plastic(
                sxx, syy, szz, sxy, r, gp, jf, s0xx, s0yy, s0zz, s0xy, sinphi, ccos, decay, MU, jp0, jp1
            )
        damp_all(vx, vy, sxx, syy, szz, sxy, damp)
        vxm *= damp[:, jf]
        sxxm *= damp[:, jf]
        szzm *= damp[:, jf]
        if record_fields is not None:
            record_fields(it, th, vx, vy, Vn, jf)
        for a, j in enumerate(jl):
            fy = 0.25 * (vy[:-2, j - 1] + vy[1:-1, j - 1] + vy[:-2, j] + vy[1:-1, j])
            np.maximum(pk[a, 0], np.abs(vx[:, j]), out=pk[a, 0])
            np.maximum(pk[a, 1, 1:-1], np.abs(fy), out=pk[a, 1, 1:-1])
            if it % nsave == 0:
                for b, i in enumerate(il):
                    seis[a, b, 0, m] = vx[i, j]
                    seis[a, b, 1, m] = fy[i - 1]
        if it % nsave == 0:
            ts[m] = th
            m += 1
            Vs.append(Vn.astype(np.float32))
            Dl = D.copy()
            cap_max_history.append(float(cap_deficit.max()))
            cap_front_history.append(float(ax[active].max()) if np.any(active) else np.nan)
            # Front position from the same slip-rate threshold used for trup.
            # Residual-strength position from D/Dc=1, interpolated in space.
            ids = np.flatnonzero((x >= 0) & np.isfinite(trup))
            xf_now = x[ids[-1]] if ids.size else 0.0
            ir = np.flatnonzero((x >= 0) & (x <= xf_now) & (D >= Dc))
            xr = np.nan
            if ir.size and ir[-1] < nx - 1:
                j = ir[-1]
                z0 = D[j] / Dc[j] - 1
                z1 = D[j + 1] / Dc[j + 1] - 1
                xr = x[j] + dx * z0 / (z0 - z1) if z0 != z1 else x[j]
            front_history.append(xf_now)
            weakening_history.append(xr)
        if it % 200 == 0:
            xf = ax[np.isfinite(trup)].max() if np.isfinite(trup).any() else 0.0
            if verbose and it % 1000 == 0:
                print(
                    f"    t={t:6.2f} front {xf:6.2f} max V {Vn.max():.3f} max slip {D.max():.2f} max plastic strain {gp.max():.3f} ({time.time() - t0:.0f} s)",
                    flush=True,
                )
            if xstop is not None and xf >= xstop:
                t_last = t
                break
    return dict(
        x=x,
        y=y,
        dx=dx,
        dt=dt,
        n=n,
        S=S,
        fs=fs,
        fd=fd,
        sn0=sn0,
        tau0=tau0,
        s0=(s0xx, s0yy, s0zz, s0xy),
        CF=CF,
        plast=plast,
        tanphi=tanphi,
        coh=coh,
        Tv=Tv,
        psi=psi_deg,
        yld=yld,
        rnuc=rnuc,
        vnuc=vnuc,
        rise=rise,
        nucleation=nucleation,
        forced_onset=onset,
        cap_deficit_max=np.array(cap_max_history),
        cap_active_front=np.array(cap_front_history),
        cap_last_active_time=np.nan if cap_last_active_time is None else cap_last_active_time,
        trup=trup,
        tdc=tdc,
        D=D,
        ylines=yl,
        xseis=np.array(xseis),
        x0=x0,
        x0_over_Lc=x0_over_Lc,
        Dc=Dc,
        front=np.array(front_history),
        residual_front=np.array(weakening_history),
        t=ts[:m],
        seis=seis[..., :m],
        pk=pk,
        V=np.array(Vs),
        gp=gp[::2, ::2].astype(np.float32),
        gp_x=x[::2],
        gp_y=y[::2],
        syy_fault=syy[:, jf].copy(),
        t_last=t_last,
        wall=time.time() - t0,
        xmax=xmax,
        ymax=ymax,
    )


def run_case(tag, params):
    RESULTS.mkdir(parents=True, exist_ok=True)
    dest = RESULTS / f"{tag}_n{params['n']}.npz"
    x0 = np.nan if params["x0_over_Lc"] is None else params["x0_over_Lc"]
    r = run(**params)
    r["x0_over_Lc"] = x0
    r["source"] = (
        "2D adaptation of SCEC TPV24/25 time weakening; original elastic split-node kernels and model"
    )
    r["nucleation_reference"] = "https://strike.scec.org/cvws/download/TPV24_25_Description_v07.pdf"
    assert r["cap_last_active_time"] < 20
    with tempfile.TemporaryDirectory(dir=RESULTS) as tmp:
        path = Path(tmp) / dest.name
        np.savez_compressed(path, **r)
        os.replace(path, dest)
    print(
        json.dumps(dict(file=str(dest), wall=r["wall"], last_forcing_time=r["cap_last_active_time"])),
        flush=True,
    )


def main():
    cases = json.loads((HERE / "cases.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["paper", *cases])
    tag = parser.parse_args().case
    for name in cases if tag == "paper" else [tag]:
        run_case(name, cases[name])
    if tag == "paper":
        import steady_pulse
        import measured_profile
        import export_data

        steady_pulse.main()
        measured_profile.main()
        export_data.main()


if __name__ == "__main__":
    main()
