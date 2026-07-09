"""One-time fisheye lens calibration -> real f, cx, cy, k1, k2 in params.json.

Replaces the `hfov`-as-focal hack with measured intrinsics. The camera model is
the OpenCV-style equidistant fisheye (camera.py):

    a=xc/zc, b=yc/zc ; r=hypot(a,b) ; th=atan(r)
    th_d = th*(1 + k1*th^2 + k2*th^4)
    u = f*(th_d/r)*a + cx ;  v = f*(th_d/r)*b + cy

CALIBRATION INPUT — correspondences between known camera-frame ray directions and
the pixel where that ray lands in the footage. Two supported ways to get them:

  (A) Checkerboard / calibration recording (preferred, NOT yet on disk):
      shoot the DJI in the SAME mode (RockSteady on/off, FOV setting) as the
      onboard footage, pointing at a planar checkerboard from several angles.
      Use `from_checkerboard(images, pattern, square_m)` which runs OpenCV's
      fisheye calibrator (cv2.fisheye.calibrate) and returns f,cx,cy,k1,k2.

  (B) Manual straight-edge / point correspondences (works with ZERO targets):
      on a single onboard frame, click pixels lying on a known straight world
      line (e.g. a track edge / a wall) plus the vanishing geometry, or pick
      world points whose camera-frame direction you can compute (e.g. the
      projected GPS line vertices). Provide them as (ray_dirs Nx3 in camera
      frame, pixels Nx2) to `fit_intrinsics`, which least-squares fits the model
      above. This is the documented fallback when no checkerboard exists.

`fit_intrinsics` is the core; `bake_to_params` writes the result so the renderer
picks it up automatically (camera.CamModel(f=..., cx=..., cy=..., k1=..., k2=...)).
"""
import numpy as np
import params as P


def _project_rays(rays, f, cx, cy, k1, k2):
    """Equidistant-fisheye projection of camera-frame ray directions -> pixels."""
    rays = np.asarray(rays, float)
    z = rays[:, 2]
    a = rays[:, 0] / z; b = rays[:, 1] / z
    r = np.hypot(a, b); r = np.where(r < 1e-9, 1e-9, r)
    th = np.arctan(r)
    th_d = th * (1.0 + k1 * th**2 + k2 * th**4)
    scale = th_d / r
    u = cx + f * scale * a
    v = cy + f * scale * b
    return np.stack([u, v], 1)


def fit_intrinsics(ray_dirs, pixels, W, H, f0=None, fit_center=True, fit_dist=True):
    """Least-squares fit of (f, cx, cy, k1, k2) to ray->pixel correspondences.

    Args:
        ray_dirs: (N,3) camera-frame directions (need not be normalised; z>0).
        pixels:   (N,2) observed pixel coords for each ray.
        W,H:      image size (for sane init / bounds).
        f0:       initial focal guess (default W from a ~90 deg equidistant lens).
        fit_center / fit_dist: include cx,cy / k1,k2 in the fit.

    Returns dict(f, cx, cy, k1, k2, rms_px, n).
    """
    from scipy.optimize import least_squares
    ray_dirs = np.asarray(ray_dirs, float)
    pixels = np.asarray(pixels, float)
    assert len(ray_dirs) == len(pixels) and len(pixels) >= 4, "need >=4 correspondences"
    f0 = f0 if f0 is not None else float(W) / (np.pi / 2)  # ~90deg equidistant
    x0 = [f0, W / 2.0, H / 2.0, 0.0, 0.0]

    def resid(x):
        f, cx, cy, k1, k2 = x
        if not fit_center:
            cx, cy = W / 2.0, H / 2.0
        if not fit_dist:
            k1, k2 = 0.0, 0.0
        uv = _project_rays(ray_dirs, f, cx, cy, k1, k2)
        return (uv - pixels).ravel()

    lo = [0.2 * f0, 0.0, 0.0, -1.0, -0.5]
    hi = [5.0 * f0, W, H, 1.0, 0.5]
    sol = least_squares(resid, x0, bounds=(lo, hi), method='trf', max_nfev=2000)
    f, cx, cy, k1, k2 = sol.x
    if not fit_center:
        cx, cy = W / 2.0, H / 2.0
    if not fit_dist:
        k1, k2 = 0.0, 0.0
    rms = float(np.sqrt(np.mean(resid([f, cx, cy, k1, k2]) ** 2)))
    return dict(f=float(f), cx=float(cx), cy=float(cy), k1=float(k1), k2=float(k2),
                rms_px=rms, n=int(len(pixels)))


def from_checkerboard(image_paths, pattern=(9, 6), square_m=0.025):
    """Calibrate from checkerboard images via OpenCV's fisheye model.

    Returns the same dict as fit_intrinsics (f is the mean of fx,fy). Requires
    opencv-python; raises a clear message if a calibration recording isn't present.
    """
    try:
        import cv2
    except Exception as e:
        raise RuntimeError(f"opencv-python needed for checkerboard cal ({e})")
    objp = np.zeros((1, pattern[0] * pattern[1], 3), np.float32)
    objp[0, :, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_m
    objpoints, imgpoints, shape = [], [], None
    for ip in image_paths:
        img = cv2.imread(ip)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); shape = gray.shape[::-1]
        ok, corners = cv2.findChessboardCorners(gray, pattern, None)
        if ok:
            objpoints.append(objp); imgpoints.append(corners)
    if len(objpoints) < 3:
        raise RuntimeError(f"only {len(objpoints)} usable checkerboard views "
                           "(need >=3) — no usable calibration recording")
    K = np.zeros((3, 3)); D = np.zeros((4, 1))
    flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
    rms, K, D, _, _ = cv2.fisheye.calibrate(
        objpoints, imgpoints, shape, K, D,
        flags=flags, criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-6))
    return dict(f=float((K[0, 0] + K[1, 1]) / 2), cx=float(K[0, 2]), cy=float(K[1, 2]),
                k1=float(D[0, 0]), k2=float(D[1, 0]), rms_px=float(rms), n=len(objpoints))


def bake_to_params(cal, path=P.PATH):
    """Write a calibration dict (f,cx,cy,k1,k2) into params.json so the renderer uses it."""
    p = P.load()
    for k in ('f', 'cx', 'cy', 'k1', 'k2'):
        if k in cal:
            p[k] = round(float(cal[k]), 4)
    P.save(p, path)
    print(f"baked lens cal -> {path}: f={p['f']:.1f} cx={p['cx']:.1f} cy={p['cy']:.1f} "
          f"k1={p['k1']:.4f} k2={p['k2']:.4f}")
    return p


def _selftest():
    """Round-trip: synthesise correspondences from known intrinsics, refit them."""
    W, H = 960, 540
    true = dict(f=300.0, cx=470.0, cy=265.0, k1=0.08, k2=-0.02)
    rng = np.random.default_rng(0)
    # random forward rays within ~the lens FOV
    th = rng.uniform(0, np.radians(70), 200)
    ph = rng.uniform(0, 2 * np.pi, 200)
    rays = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], 1)
    px = _project_rays(rays, **true)
    px += rng.normal(0, 0.3, px.shape)  # sub-pixel noise
    fit = fit_intrinsics(rays, px, W, H)
    print("lens-cal self-test (refit known intrinsics from noisy correspondences):")
    for k in ('f', 'cx', 'cy', 'k1', 'k2'):
        print(f"  {k:3s} true {true[k]:+9.3f}  fit {fit[k]:+9.3f}")
    print(f"  rms {fit['rms_px']:.3f} px over {fit['n']} pts")
    assert abs(fit['f'] - true['f']) < 5 and fit['rms_px'] < 1.0, "self-test FAILED"
    print("  OK")


if __name__ == '__main__':
    import sys
    if '--checkerboard' in sys.argv:
        import glob
        i = sys.argv.index('--checkerboard')
        imgs = sorted(glob.glob(sys.argv[i + 1]))
        print(f"calibrating from {len(imgs)} images matching {sys.argv[i+1]}")
        cal = from_checkerboard(imgs)
        print("cal:", {k: round(v, 4) for k, v in cal.items()})
        if '--save' in sys.argv:
            bake_to_params(cal)
    else:
        _selftest()
