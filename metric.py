"""Regression metric: how much of the projected racing line lands on the track.

This turns "does the line/ghost land in the right place?" into a single number so
calibration / registration / fusion changes are MEASURABLE instead of eyeballed.

For a handful of evaluation frames it:
  1. projects the hero racing line (hero future GPS) into the frame through the
     current camera model + pose (exactly as ghost_render does),
  2. detects drivable tarmac by colour (shared with autocal.tarmac_mask),
  3. scores the fraction of the on-screen, in-road-band line that lands on tarmac.

`line_on_track(p, frames=...)` returns a dict with the aggregate score plus per-frame
detail. Run as a CLI to print the score for the current params.json:

    python metric.py                       # default eval frames
    python metric.py --frames 30,150,300   # custom frames
    python metric.py --baseline out/metric_baseline.json   # save a snapshot to diff later
"""
import os, glob, json, argparse
import numpy as np
from PIL import Image

from render import build_interp, at
import camera as cammod
import params as P

# Reuse the tarmac detector + road band from the autocal objective so the metric
# and the optimiser agree on what "on track" means.
from autocal import tarmac_mask

# Default evaluation frames spanning the hero lap (indices into sorted frames/).
DEFAULT_EVAL = [30, 70, 110, 150, 190, 230, 270, 310, 350, 390, 430, 470, 510, 540]


def _road_band(W, H):
    band = np.zeros((H, W), bool)
    band[int(H * 0.45):int(H * 0.95), int(W * 0.05):int(W * 0.85)] = True
    return band


def _project_hero_line(I, p, cam, gi):
    """Project the hero future-GPS racing line into frame index gi. -> Nx2 uv (valid only)."""
    t_v = p['win_start'] + gi / p['fps']
    t_x = t_v - p['offset']
    if not (I['t'].min() <= t_x <= I['t'].max()):
        return None
    E0, N0, hd, sp = at(I, t_x)
    cam_pos = cammod.mount_camera_pos(np.array([E0, N0, 0.]), hd,
                                      fwd_off=p['fwd'], left_off=p['left'], up_off=p['cam_h'])
    r, d, f = cammod.basis_from(hd, np.radians(p['pitch']), np.radians(p['roll']), np.radians(p['yaw']))
    tt = t_x + np.arange(0.05, 8.0, 0.05)
    Ee = np.interp(tt, I['t'], I['E']); Nn = np.interp(tt, I['t'], I['N'])
    ss = np.cumsum(np.hypot(np.diff(Ee, prepend=E0), np.diff(Nn, prepend=N0)))
    keep = ss <= p['look']
    Ph = np.stack([Ee[keep], Nn[keep], np.zeros(keep.sum())], 1)
    uv, val, _ = cammod.project(cam, cam_pos, r, d, f, Ph)
    uv = uv[val]
    return uv if len(uv) >= 2 else None


def _densify(uv, step_px=3.0):
    """Resample the polyline so we measure by arc length, not vertex count."""
    pts = []
    for k in range(len(uv) - 1):
        a, b = uv[k], uv[k + 1]
        dlen = np.hypot(*(b - a))
        n = max(1, int(dlen / step_px))
        for j in range(n):
            pts.append(a + (b - a) * j / n)
    pts.append(uv[-1])
    return np.array(pts)


def score_frame(path, gi, I, p, cam):
    """Fraction of the in-band projected line that lands on tarmac for one frame.

    Returns (frac_on_track, n_in_band) or (None, 0) if the line is not evaluable.
    """
    W, H = int(p['W']), int(p['H'])
    rgb = np.asarray(Image.open(path).convert('RGB')).astype(float)
    mask = tarmac_mask(rgb)
    band = _road_band(W, H)
    uv = _project_hero_line(I, p, cam, gi)
    if uv is None:
        return None, 0
    pts = _densify(uv)
    u = pts[:, 0]; v = pts[:, 1]
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if inb.sum() < 3:
        return None, 0
    ui = np.clip(u[inb].astype(int), 0, W - 1)
    vi = np.clip(v[inb].astype(int), 0, H - 1)
    in_band = band[vi, ui]
    if in_band.sum() < 3:
        return None, 0
    on_road = mask[vi, ui]
    return float(on_road[in_band].mean()), int(in_band.sum())


def _project_ghost_line(I, p, cam, gi, gh):
    """Project the ghost upcoming fast line into frame gi (mirrors ghost_render). -> uv valid."""
    t_v = p['win_start'] + gi / p['fps']
    t_x = t_v - p['offset']
    if not (I['t'].min() <= t_x <= I['t'].max()):
        return None
    E0, N0, hd, sp = at(I, t_x)
    cam_pos = cammod.mount_camera_pos(np.array([E0, N0, 0.]), hd,
                                      fwd_off=p['fwd'], left_off=p['left'], up_off=p['cam_h'])
    r, d, f = cammod.basis_from(hd, np.radians(p['pitch']), np.radians(p['roll']), np.radians(p['yaw']))
    # anchor = nearest ghost station to hero, then `look` metres of ghost line ahead
    j = int(np.argmin((gh['E'] - E0) ** 2 + (gh['N'] - N0) ** 2))
    lead = p['ghost_lead_m'] if p['ghost_mode'] == 'chase' else 0.0
    sg = min(gh['s'][j] + lead, gh['s'][-1])
    tg = np.interp(sg, gh['s'], gh['t'])
    gtt = tg + np.arange(0.0, 6.0, 0.04)
    gEE = np.interp(gtt, gh['t'], gh['E']); gNN = np.interp(gtt, gh['t'], gh['N'])
    gpos0 = (np.interp(tg, gh['t'], gh['E']), np.interp(tg, gh['t'], gh['N']))
    gss = np.cumsum(np.hypot(np.diff(gEE, prepend=gpos0[0]), np.diff(gNN, prepend=gpos0[1])))
    gk = gss <= min(p['look'], 16.0)
    Pg = np.stack([gEE[gk], gNN[gk], np.zeros(gk.sum())], 1)
    uv, val, _ = cammod.project(cam, cam_pos, r, d, f, Pg)
    uv = uv[val]
    return uv if len(uv) >= 2 else None


def _score_uv(uv, mask, band, W, H):
    pts = _densify(uv)
    u = pts[:, 0]; v = pts[:, 1]
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if inb.sum() < 3:
        return None, 0
    ui = np.clip(u[inb].astype(int), 0, W - 1); vi = np.clip(v[inb].astype(int), 0, H - 1)
    in_band = band[vi, ui]
    if in_band.sum() < 3:
        return None, 0
    return float(mask[vi, ui][in_band].mean()), int(in_band.sum())


def ghost_on_track(p=None, frames=None, frames_dir='frames',
                   ghost_path='data/ghost_lap.npz', register=False, verbose=False):
    """Same metric but for the GHOST fast line (where per-corner registration matters)."""
    if p is None:
        p = P.load()
    if frames is None:
        frames = DEFAULT_EVAL
    I = build_interp(p['xrk'], register=register)
    cam = cammod.CamModel(W=int(p['W']), H=int(p['H']), hfov_deg=p['hfov'],
                          model=p['model'], k1=p['k1'], k2=p['k2'],
                          f=p.get('f'), cx=p.get('cx'), cy=p.get('cy'))
    dd = np.load(ghost_path)
    gs = np.concatenate([[0], np.cumsum(np.hypot(np.diff(dd['E']), np.diff(dd['N'])))])
    gh = dict(t=dd['t'], E=dd['E'], N=dd['N'], hd=dd['hd'], s=gs)
    W, H = int(p['W']), int(p['H'])
    band = _road_band(W, H)
    allf = sorted(glob.glob(os.path.join(frames_dir, 'f_*.jpg')))
    fracs = []
    for i in frames:
        if i >= len(allf):
            continue
        fp = allf[i]; gi = int(os.path.basename(fp)[2:6]) - 1
        uv = _project_ghost_line(I, p, cam, gi, gh)
        if uv is None:
            continue
        rgb = np.asarray(Image.open(fp).convert('RGB')).astype(float)
        frac, nb = _score_uv(uv, tarmac_mask(rgb), band, W, H)
        if frac is not None:
            fracs.append(frac)
        if verbose:
            print(f"  ghost frame {i:4d}: frac_on_track={None if frac is None else round(frac,3)} n={nb}")
    return dict(score=float(np.mean(fracs)) if fracs else float('nan'), n_frames=len(fracs))


def line_on_track(p=None, frames=None, frames_dir='frames', ghost_path=None,
                  register=False, verbose=False):
    """Aggregate line-on-track score over the eval frames.

    Returns dict: {score, n_frames, per_frame:[...], frames:[...]}.
    `score` is the mean over evaluable frames of the fraction of the in-road-band
    projected hero line that lands on detected tarmac (0..1, higher = better).
    register=True applies the per-corner centerline snap to the hero line (the
    same correction the live render uses) so the metric measures the registered
    trajectory.
    """
    if p is None:
        p = P.load()
    if frames is None:
        frames = DEFAULT_EVAL
    I = build_interp(p['xrk'], register=register)
    cam = cammod.CamModel(W=int(p['W']), H=int(p['H']), hfov_deg=p['hfov'],
                          model=p['model'], k1=p['k1'], k2=p['k2'],
                          f=p.get('f'), cx=p.get('cx'), cy=p.get('cy'))
    allf = sorted(glob.glob(os.path.join(frames_dir, 'f_*.jpg')))
    per = []
    fracs = []
    for i in frames:
        if i >= len(allf):
            continue
        fp = allf[i]
        gi = int(os.path.basename(fp)[2:6]) - 1
        frac, nb = score_frame(fp, gi, I, p, cam)
        per.append(dict(frame=i, gi=gi, frac=frac, n=nb))
        if frac is not None:
            fracs.append(frac)
        if verbose:
            print(f"  frame {i:4d}: frac_on_track={frac if frac is None else round(frac,3)}  n={nb}")
    score = float(np.mean(fracs)) if fracs else float('nan')
    return dict(score=score, n_frames=len(fracs), per_frame=per, frames=list(frames))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', default='', help='comma indices, default a lap-spanning set')
    ap.add_argument('--frames_dir', default='frames')
    ap.add_argument('--baseline', default='', help='write the result json here for later diffing')
    ap.add_argument('--compare', default='', help='compare against a previously saved baseline json')
    ap.add_argument('--register', action='store_true', help='apply per-corner centerline snap to the hero line')
    a = ap.parse_args()
    fr = [int(x) for x in a.frames.split(',')] if a.frames else None
    res = line_on_track(frames=fr, frames_dir=a.frames_dir, register=a.register, verbose=True)
    print(f"\nLINE-ON-TRACK score = {res['score']:.4f}  ({res['n_frames']} evaluable frames)")
    if a.compare and os.path.exists(a.compare):
        old = json.load(open(a.compare))
        d = res['score'] - old['score']
        print(f"vs baseline {old['score']:.4f}  -> delta {d:+.4f}  ({'BETTER' if d>0 else 'worse' if d<0 else 'same'})")
    if a.baseline:
        json.dump(res, open(a.baseline, 'w'), indent=2)
        print(f"saved baseline -> {a.baseline}")
