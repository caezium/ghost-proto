"""Build data/ghost_lap.npz from a parquet + [t0,t1] lap window.

ENU origin = the HERO file (params['xrk']) so hero & ghost share one metric frame.

GPS bias correction (LIVE path): when the ghost comes from a DIFFERENT file than
the hero, the ghost lap is snapped PER-CORNER onto a session-averaged centerline
(registration.py) to remove corner-dependent inter-session GPS bias — replacing
the old global-translation hack. For a SAME-FILE pairing (current live default:
hero & ghost both 0659) the two laps already share one GPS solution and snapping
toward the multi-lap MEDIAN only pulls the ghost off its true line (verified: it
lowers the ghost-on-track metric), so registration auto-disables. `register`:
  None  -> auto (on iff ghost file != hero file)   [default]
  True  -> force on
  False -> force off

Importable: call build_ghost(pq, t0, t1, register=None) from other modules.
CLI (unchanged, so run_all.sh keeps working):
    build_ghost.py <ghost_parquet> <t0> <t1> [--no-register|--register]
"""
import sys, os
import numpy as np
from telemetry import load_xrk, clean_gps, to_enu
import params as P


def _smooth(x, k=15):
    ker = np.ones(k) / k
    return np.convolve(x, ker, 'same')


def build_ghost(pq, t0, t1, register=None, out='data/ghost_lap.npz', verbose=True):
    """Build the ghost lap npz. Returns the saved dict (t,E,N,hd,laptime,tag).

    register=None auto-enables registration only for a cross-file pairing.
    """
    hero = P.load()['xrk']
    if register is None:
        register = os.path.realpath(pq) != os.path.realpath(hero)
    h = clean_gps(load_xrk(hero))
    origin = (h['lat'].median(), h['lon'].median(), h['alt'].median())
    g = to_enu(clean_gps(load_xrk(pq)), *origin)
    t = g['t'].to_numpy(); m = (t >= t0) & (t <= t1); sub = g[m].copy()
    E = sub['E'].to_numpy(); N = sub['N'].to_numpy(); tt = sub['t'].to_numpy() - t0
    E = _smooth(E); N = _smooth(N)

    bias_info = "off"
    if register:
        try:
            from registration import session_centerline, snap_to_centerline
            cE, cN, nlaps = session_centerline(hero)
            E, N, bias = snap_to_centerline(E, N, cE, cN)
            E = _smooth(E, 9); N = _smooth(N, 9)  # re-smooth after the per-corner shift
            bias_info = f"per-corner snap onto {nlaps}-lap centerline (median |{np.median(np.abs(bias)):.2f}| m)"
        except Exception as e:
            # never break the pipeline if registration can't run — fall back to raw
            bias_info = f"SKIPPED ({e})"

    hd = np.unwrap(np.arctan2(np.gradient(N), np.gradient(E)))
    np.savez(out, t=tt, E=E, N=N, hd=hd, laptime=t1 - t0, tag='ghost')
    if verbose:
        print(f"ghost: {len(tt)} pts, {t1 - t0:.2f}s lap (origin from {hero.split('/')[-1]}); registration: {bias_info}")
    return dict(t=tt, E=E, N=N, hd=hd, laptime=t1 - t0, tag='ghost')


if __name__ == '__main__':
    pq = sys.argv[1]; t0 = float(sys.argv[2]); t1 = float(sys.argv[3])
    register = None  # auto
    if '--no-register' in sys.argv:
        register = False
    elif '--register' in sys.argv:
        register = True
    build_ghost(pq, t0, t1, register=register)
