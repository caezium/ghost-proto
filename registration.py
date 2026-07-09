"""GPS bias correction by snapping a lap onto a session-averaged centerline.

The old `lap_hunt.register` removed inter-lap GPS bias with ONE global (dx,dy)
translation. That cannot fix a bias that varies around the track (GPS multipath
is corner-dependent). This module:

  1. `session_centerline()` — builds a robust, session-averaged centerline from
     EVERY clean lap in data/session/xrk_*.parquet, in the hero ENU frame. Each
     lap is phase-resampled (0..1 around the loop, anchored at the start/finish
     gate) and the laps are MEDIANED per phase station -> a smooth reference line
     that averages out per-lap GPS noise.

  2. `snap_to_centerline()` — corrects a single lap PER-CORNER: for each point it
     finds the nearest centerline station and shifts it LATERALLY (along the local
     centerline normal) onto the centerline, leaving along-track position alone.
     The lateral correction is smoothed so we remove the slow corner-dependent
     bias without injecting the centerline's own residual jitter or collapsing
     genuine line differences. `max_shift_m` clamps it so a real racing-line
     choice isn't flattened onto the mean line.

This is the "tighter centerline-snap" the README flagged as the next lever, and it
replaces the global-translation hack in the live ghost-build path.
"""
import os, glob
import numpy as np

from telemetry import load_xrk, clean_gps, to_enu
from lap_detect import detect_laps


def _resample_loop(E, N, n=400):
    """Resample a closed-ish lap polyline to n points equally spaced by arc length."""
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(E), np.diff(N)))])
    if s[-1] < 1e-6:
        return E[:1].repeat(n), N[:1].repeat(n)
    u = np.linspace(0.0, s[-1], n)
    return np.interp(u, s, E), np.interp(u, s, N)


def _phase_align(refE, refN, E, N):
    """Roll (E,N) so its start best matches the reference start (handles gate offset).

    Laps from different files may start a few metres apart at the gate; we pick the
    cyclic shift minimising start-point distance so stations line up around the loop.
    """
    d = (E - refE[0]) ** 2 + (N - refN[0]) ** 2
    k = int(np.argmin(d))
    return np.roll(E, -k), np.roll(N, -k)


def session_centerline(hero_xrk, session_glob='data/session/xrk_0*.parquet',
                       n=400, lap_lo=40.0, lap_hi=80.0):
    """Median centerline (E,N each length n) over all clean session laps, hero ENU frame.

    Returns (cE, cN) resampled equally by arc length around the loop.
    """
    h = clean_gps(load_xrk(hero_xrk))
    origin = (h['lat'].median(), h['lon'].median(), h['alt'].median())
    laps_EN = []
    ref = None
    for f in sorted(glob.glob(session_glob)):
        try:
            g, laps, _ = detect_laps(f, origin)
        except Exception:
            continue
        t = g['t'].to_numpy(); E = g['E'].to_numpy(); N = g['N'].to_numpy()
        # light smooth (same as lap_detect uses internally for the gate)
        k = np.ones(9) / 9
        E = np.convolve(E, k, 'same'); N = np.convolve(N, k, 'same')
        for a, b, d in laps:
            if not (lap_lo < d < lap_hi):
                continue
            m = (t >= a) & (t <= b)
            if m.sum() < 20:
                continue
            rE, rN = _resample_loop(E[m], N[m], n)
            if ref is None:
                ref = (rE, rN)
            else:
                rE, rN = _phase_align(ref[0], ref[1], rE, rN)
            laps_EN.append((rE, rN))
    if not laps_EN:
        raise RuntimeError(f"no clean laps found under {session_glob}")
    AE = np.stack([e for e, _ in laps_EN]); AN = np.stack([n_ for _, n_ in laps_EN])
    cE = np.median(AE, axis=0); cN = np.median(AN, axis=0)
    # light closing smooth on the centerline itself
    k = np.ones(7) / 7
    cE = np.convolve(np.r_[cE[-3:], cE, cE[:3]], k, 'same')[3:-3]
    cN = np.convolve(np.r_[cN[-3:], cN, cN[:3]], k, 'same')[3:-3]
    return cE, cN, len(laps_EN)


def _centerline_normals(cE, cN):
    """Unit tangent and left-normal at each centerline station (closed loop)."""
    dE = np.gradient(cE); dN = np.gradient(cN)
    tlen = np.hypot(dE, dN) + 1e-9
    tE = dE / tlen; tN = dN / tlen
    # left normal = rotate tangent +90 deg
    nE = -tN; nN = tE
    return tE, tN, nE, nN


def snap_to_centerline(E, N, cE, cN, max_shift_m=8.0, smooth=11):
    """Per-corner LATERAL snap of (E,N) onto centerline (cE,cN).

    For each lap point: nearest centerline station -> signed lateral offset along
    that station's normal -> we move the point onto the centerline laterally
    (along-track position preserved). The lateral correction is smoothed and
    clamped so we remove slow corner-dependent GPS bias without flattening the
    real racing line. Returns (E2, N2).
    """
    cE = np.asarray(cE); cN = np.asarray(cN)
    tE, tN, nE, nN = _centerline_normals(cE, cN)
    E = np.asarray(E, float); N = np.asarray(N, float)
    # nearest centerline station for each lap point (chunked for memory)
    idx = np.empty(len(E), int)
    for s in range(0, len(E), 256):
        sl = slice(s, s + 256)
        d2 = (E[sl, None] - cE[None, :]) ** 2 + (N[sl, None] - cN[None, :]) ** 2
        idx[sl] = np.argmin(d2, axis=1)
    # signed lateral distance of the point from its nearest centerline station
    dx = E - cE[idx]; dy = N - cN[idx]
    lateral = dx * nE[idx] + dy * nN[idx]           # +ve = left of centerline
    # the correction that removes the lateral offset = -lateral along the normal,
    # but we only remove the SMOOTH (corner-scale) component -> bias, not line shape.
    if smooth > 1 and len(lateral) > smooth:
        k = np.ones(smooth) / smooth
        bias = np.convolve(np.r_[lateral[:smooth], lateral, lateral[-smooth:]], k, 'same')[smooth:-smooth]
    else:
        bias = lateral
    bias = np.clip(bias, -max_shift_m, max_shift_m)
    E2 = E - bias * nE[idx]
    N2 = N - bias * nN[idx]
    return E2, N2, bias


if __name__ == '__main__':
    import sys
    hero = sys.argv[1] if len(sys.argv) > 1 else 'data/session/xrk_0659.parquet'
    cE, cN, nlaps = session_centerline(hero)
    print(f"centerline from {nlaps} clean session laps, {len(cE)} stations")
    print(f"  extent E {cE.min():.1f}..{cE.max():.1f}  N {cN.min():.1f}..{cN.max():.1f}")
    # sanity: snapping the centerline to itself should barely move it
    E2, N2, bias = snap_to_centerline(cE.copy(), cN.copy(), cE, cN)
    print(f"  self-snap residual: max |shift| = {np.abs(bias).max():.3f} m (expect ~0)")
