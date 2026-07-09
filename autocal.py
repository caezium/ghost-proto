"""Headless auto-calibration for the ghost overlay.

NO checkerboard, NO labeled ground truth. The automatic objective exploits one fact:
the HERO kart physically drives on the track, so the hero's own future GPS path,
projected through a correctly-calibrated camera, must lie ON the visible tarmac and
trace it smoothly. We therefore:

  1. Detect the tarmac surface per frame by colour (low saturation, mid-low value,
     neutral R~=G~=B) vs grass (green, saturated) and sky (bright).
  2. Project the hero racing line (camera.project of hero future GPS) into each frame.
  3. Score = fraction of projected line length that lands on tarmac, rewarding a
     LONGER on-screen line (good FOV/pose lets you see far) and penalising lateral
     jitter off the road. Averaged over several frames spanning the lap.

Coordinate-descent + a couple of random restarts over (offset,hfov,yaw,pitch,cam_h,roll)
in roughly the README's tune order. This cannot recover true lens intrinsics (no
calibration target), but it CAN seat the line on the road, which is the §4 question.
"""
import warnings; warnings.filterwarnings('ignore')
import os, glob, numpy as np
from PIL import Image
from render import build_interp, at
import camera as cammod
import params as P

W, H = 960, 540

# ---------- tarmac surface detector ----------
def tarmac_mask(rgb):
    """Boolean HxW mask of 'drivable tarmac'. Tuned from sampled patches:
    tarmac sat~0.04 val~48 neutral; grass sat~0.40 greenish; sky val>120."""
    r = rgb[..., 0]; g = rgb[..., 1]; b = rgb[..., 2]
    mx = rgb.max(2); mn = rgb.min(2)
    sat = (mx - mn) / (mx + 1e-6)
    val = mx
    greenish = (g > r + 6) & (g > b + 6)            # grass / kart green
    gray = sat < 0.22                               # tarmac is near-neutral
    midval = (val > 14) & (val < 135)               # darker than sky, not pure black
    return gray & midval & (~greenish)

# precomputed per evaluation frame
class Frame:
    def __init__(self, path, gi):
        self.path = path; self.gi = gi
        rgb = np.asarray(Image.open(path).convert('RGB')).astype(float)
        self.mask = tarmac_mask(rgb)
        # restrict scoring to the lower-center "road can be here" band; the kart body
        # occupies the lower-right and bottom, sky the top.
        self.roadband = np.zeros((H, W), bool)
        self.roadband[int(H*0.45):int(H*0.95), int(W*0.05):int(W*0.85)] = True

def load_eval_frames(indices, frames_dir='frames'):
    allf = sorted(glob.glob(os.path.join(frames_dir, 'f_*.jpg')))
    out = []
    for i in indices:
        fp = allf[i]; gi = int(os.path.basename(fp)[2:6]) - 1
        out.append(Frame(fp, gi))
    return out

# ---------- project the hero line for one frame & param set ----------
def hero_line_uv(I, p, cam, gi):
    t_v = p['win_start'] + gi / p['fps']; t_x = t_v - p['offset']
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
    if len(uv) < 2:
        return None
    return uv

def make_cam(p):
    return cammod.CamModel(W=W, H=H, hfov_deg=p['hfov'], model=p['model'], k1=p['k1'], k2=p['k2'])

# ---------- objective ----------
def score_frame(fr, I, p, cam, debug=False):
    uv = hero_line_uv(I, p, cam, fr.gi)
    if uv is None:
        return -1.0, {}
    # densify the polyline so we measure by ARC LENGTH not vertex count
    pts = []
    for k in range(len(uv) - 1):
        a, b = uv[k], uv[k + 1]
        d = np.hypot(*(b - a))
        n = max(1, int(d / 3))
        for j in range(n):
            pts.append(a + (b - a) * j / n)
    pts.append(uv[-1])
    pts = np.array(pts)
    u = pts[:, 0]; v = pts[:, 1]
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if inb.sum() < 3:
        return -0.5, {}
    ui = np.clip(u[inb].astype(int), 0, W - 1); vi = np.clip(v[inb].astype(int), 0, H - 1)
    on_road = fr.mask[vi, ui]
    in_band = fr.roadband[vi, ui]
    # only judge points within the plausible road band; points above horizon / on the
    # kart body are neither rewarded nor (heavily) penalised, but going OUT of band high
    # up (sky) is penalised lightly via the band fraction.
    nb = in_band.sum()
    if nb < 3:
        return -0.3, {}
    frac_road = on_road[in_band].mean()                 # fraction of in-band line on tarmac
    # reward a longer visible, in-band line (good pose sees far down the road)
    length_px = np.hypot(*(pts[inb][-1] - pts[inb][0])) if inb.sum() > 1 else 0.0
    length_term = min(length_px / 300.0, 1.0)
    band_frac = nb / max(inb.sum(), 1)                  # how much of the on-screen line is in the road band
    # NEAR-ANCHOR: the line's closest point is just ahead of the kart, so it must appear
    # LOW in the frame (kart is directly below the camera). This pins pitch+cam_h jointly
    # and kills degenerate fits where the whole line floats up near the horizon.
    v_near = v[inb].max()                               # lowest (largest-v) on-screen point
    anchor = np.clip((v_near - 0.55 * H) / (0.30 * H), 0.0, 1.0)  # 0 if near pt is high, 1 if low
    sc = frac_road * (0.6 + 0.25 * length_term + 0.15 * anchor) * (0.5 + 0.5 * band_frac)
    info = dict(frac_road=round(frac_road, 3), length=round(length_px), n=int(nb),
                band_frac=round(band_frac, 2), v_near=round(v_near))
    return sc, info

HFOV_PRIOR = 115.0   # RockSteady physical spec; soft anchor to break lens<->pose degeneracy
# Physically defensible fisheye range for the DJI Action 4 across its FOV modes.
# A 200-deg "fit" (see params.json.bak-auto) is the lens<->pose degeneracy talking,
# not a real lens — it is hard-rejected at save time.
HFOV_MIN, HFOV_MAX = 100.0, 155.0

def objective(p, frames, I=None, cam=None):
    if I is None:
        I = build_interp(p['xrk'])
    cam = make_cam(p)
    ss = []
    for fr in frames:
        s, _ = score_frame(fr, I, p, cam)
        ss.append(s)
    base = float(np.mean(ss))
    # soft prior: penalty for straying from the spec FOV. Stronger than before
    # (~0.05 at 30 deg off) so the optimiser can't trade an implausible FOV against
    # pose to fake a fit — the classic lens<->pose degeneracy.
    base -= 0.05 * ((p['hfov'] - HFOV_PRIOR) / 30.0) ** 2
    return base

# ---------- coordinate descent ----------
# (key, lo, hi) bounds keep the search physically sane (no degenerate fits).
# hfov bound is the real fisheye range; offset/pitch/etc. are pose, which is what
# the colour objective CAN identify once the lens scale is pinned.
BOUNDS = dict(offset=(33.5, 36.0), hfov=(HFOV_MIN, HFOV_MAX), yaw=(-16.0, 6.0),
              pitch=(-16.0, 2.0), cam_h=(0.5, 2.0), roll=(-6.0, 6.0))


def assert_sane(p):
    """Hard sanity gate: reject degenerate calibrations before they are saved."""
    hf = float(p['hfov'])
    assert HFOV_MIN - 1 <= hf <= HFOV_MAX + 1, (
        f"hfov={hf:.1f} is non-physical for this lens "
        f"(expected {HFOV_MIN}-{HFOV_MAX}); refusing to save a degenerate fit")
    assert -20 <= float(p['pitch']) <= 5, f"pitch={p['pitch']} out of sane range"
    assert 0.3 <= float(p['cam_h']) <= 2.5, f"cam_h={p['cam_h']} out of sane range"
    return True

def coord_descent(p0, frames, order, I, steps=None, passes=4, verbose=True):
    p = dict(p0)
    if steps is None:
        steps = dict(offset=0.4, hfov=8.0, yaw=3.0, pitch=3.0, cam_h=0.25, roll=2.0)
    cur = steps.copy()
    best = objective(p, frames, I=I)
    for it in range(passes):
        improved = False
        for k in order:
            lo, hi = BOUNDS[k]; st = cur[k]
            # try +/- step; if neither helps, shrink this var's step
            cand = []
            for d in (+st, -st):
                v = float(np.clip(p[k] + d, lo, hi))
                if v == p[k]:
                    continue
                q = dict(p); q[k] = v
                cand.append((objective(q, frames, I=I), k, v))
            cand.sort(reverse=True)
            if cand and cand[0][0] > best + 1e-4:
                best = cand[0][0]; p[k] = cand[0][2]; improved = True
            else:
                cur[k] = st * 0.5
        if verbose:
            print(f"  pass {it+1}: score={best:+.4f}  "
                  + " ".join(f"{k}={p[k]:+.2f}" for k in order))
        if not improved and all(cur[k] < dict(offset=0.05, hfov=1.0, yaw=0.4, pitch=0.4, cam_h=0.04, roll=0.4)[k] for k in order):
            break
    return p, best


if __name__ == '__main__':
    import sys
    p0 = P.load()
    I = build_interp(p0['xrk'])
    # more eval frames = more robust objective, still fast (in-process)
    EVAL = [30, 70, 110, 150, 190, 230, 270, 310, 350, 390, 430, 470, 510, 540]
    frames = load_eval_frames(EVAL)
    print(f"eval frames: {EVAL}")
    base = objective(p0, frames, I=I)
    print(f"baseline objective (DEFAULTS) = {base:+.4f}")

    # README tune order: offset -> hfov -> yaw -> pitch+cam_h -> roll.
    # If a REAL lens calibration is baked (explicit f from lenscal.py), the lens
    # scale is pinned, so we DROP hfov from the fit — fitting both lens scale and
    # pose against a colour mask is the degeneracy that produced the 200-deg fit.
    ORDER = ['offset', 'hfov', 'yaw', 'pitch', 'cam_h', 'roll']
    if p0.get('f') is not None:
        ORDER = [k for k in ORDER if k != 'hfov']
        print("explicit lens f present -> pose-only fit (hfov pinned)")
    best_p, best_s = coord_descent(p0, frames, ORDER, I, passes=6)
    print(f"\ncoord-descent best = {best_s:+.4f}")

    # random restarts to escape the hand-tuned basin
    rng = np.random.default_rng(0)
    for r in range(4):
        q = dict(p0)
        for k in ['yaw', 'pitch', 'cam_h', 'hfov', 'roll', 'offset']:
            lo, hi = BOUNDS[k]; q[k] = float(rng.uniform(lo, hi))
        rp, rs = coord_descent(q, frames, ORDER, I, passes=6, verbose=False)
        print(f"restart {r}: start-rand -> {rs:+.4f}  "
              + " ".join(f"{k}={rp[k]:+.2f}" for k in ORDER))
        if rs > best_s:
            best_s = rs; best_p = rp

    print("\n=== BEST ===")
    print(f"objective {best_s:+.4f} (baseline {base:+.4f})")
    for k in ORDER:
        print(f"  {k:8s} {p0[k]:+8.2f}  ->  {best_p[k]:+8.2f}")
    if '--save' in sys.argv:
        out = P.load()
        for k in ORDER:
            out[k] = round(float(best_p[k]), 3)
        # HARD GATE: never persist a degenerate fit (the 200-deg hfov problem)
        assert_sane(out)
        P.save(out)
        print("saved tuned params to params.json (passed sanity gate)")
    elif best_s > base:
        try:
            assert_sane({**p0, **{k: best_p[k] for k in ORDER}})
            print("(result passes sanity gate; rerun with --save to persist)")
        except AssertionError as e:
            print(f"WARNING: best fit is degenerate, would be rejected on save: {e}")
