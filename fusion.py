"""GPS + IMU fusion for a smoother, dropout-robust ghost trajectory.

Wraps the loosely-coupled GPS/IMU EKF (ekf.GpsImuEKF, copied standalone from the
kart-telemetry-experiment pipeline) for this project's XRK data.

What's fused and what ISN'T (honest, data-limited):
  * FUSED — trajectory + heading: GPS position/speed/course updates a constant-
    turn-rate prediction driven by the XRK yaw rate. Output is a smooth, high-rate
    E/N/heading that rides through GPS jitter and short dropouts. This is the real
    win and what the renderer consumes.
  * NOT fused — a per-frame camera PITCH/ROLL. That needs a body-frame 3-axis
    gyro+accel (Mahony AHRS, ekf.attitude_filter). The XRK parquet here exposes
    only GPS-derived horizontal accel + GPS_Yaw_Rate — no body IMU — and the DJI's
    own IMU is post-RockSteady (gimbal-stabilised, not the kart body), so neither
    yields a trustworthy kart attitude. Camera pitch/roll therefore stay the
    calibrated static values. The attitude_filter plumbing is wired and ready
    (see `attitude_from_imu`) for the day a Pro-cam raw-gyro clip or a MyChron
    6 2T IMU pairing exists on disk.

XRK GPS_Yaw_Rate notes (measured on xrk_0659): it is in deg/s, sign-INVERTED vs
the ENU (CCW+) heading derivative, and contaminated with large spikes. We convert
to rad/s, flip sign, and robustly clip before feeding the EKF; GPS course updates
keep heading honest regardless.

MEASURED FINDING (xrk_0659, do not skip): with 100 Hz / 100 %-valid GPS the EKF
is NOT a trajectory-quality win — a 9-tap moving average is ~5x smoother
(RMS 2nd-diff 0.073 vs 0.36 m) and, in a simulated 10 Hz + 2 s-dropout test, the
EKF only beat linear interpolation on PEAK error (5.2 vs 6.4 m) while losing on
RMS (1.70 vs 0.85 m) because the XRK yaw rate is too noisy to dead-reckon well.
So fusion is OFF by default in the live path (build_interp(fuse=False)); it is a
validated, opt-in capability for sparse-GPS / dropout-prone sessions or a future
cross-source pairing. Forcing it on would add corner-lag risk for no gain here.
"""
import numpy as np

from telemetry import load_xrk, clean_gps, to_enu
from ekf import run_gps_imu_ekf, attitude_filter  # noqa: F401  (attitude_filter re-exported)

# GPS_Yaw_Rate (deg/s) -> EKF yaw rate (rad/s about ENU vertical, CCW+):
# measured sign is inverted vs d(heading)/dt, so negate.
YAWRATE_SIGN = -1.0
YAWRATE_CLIP_DPS = 200.0   # |yaw rate| above this is a GPS glitch, not a kart turn


def _clean_yawrate(yawrate_dps, fix_valid=None):
    yr = np.array(yawrate_dps, float)
    yr[~np.isfinite(yr)] = 0.0
    yr = np.clip(yr, -YAWRATE_CLIP_DPS, YAWRATE_CLIP_DPS)
    return np.radians(yr) * YAWRATE_SIGN


def fuse_trajectory(parquet, origin=None, t0=None, t1=None, **ekf_kwargs):
    """Run the GPS+IMU EKF over an XRK file -> smooth high-rate trajectory.

    Returns dict(t, E, N, hd, sp, gyro_bias, innov). E/N in the ENU frame of
    `origin` (lat,lon,alt) or the file's own median if origin is None.
    """
    g = clean_gps(load_xrk(parquet))
    g = to_enu(g, *origin) if origin else to_enu(g)
    t = g['t'].to_numpy()
    if t0 is not None or t1 is not None:
        m = np.ones(len(t), bool)
        if t0 is not None: m &= t >= t0
        if t1 is not None: m &= t <= t1
        g = g[m].copy(); t = t[m]
    E = g['E'].to_numpy(); N = g['N'].to_numpy()
    sp = g['speed'].to_numpy()
    yr = _clean_yawrate(g['yawrate'].to_numpy())

    res = run_gps_imu_ekf(
        t, yr,
        gps_t=t, gps_E=E, gps_N=N, gps_speed=sp,
        **ekf_kwargs,
    )
    return dict(t=res.t, E=res.posE, N=res.posN, hd=res.heading, sp=res.vel,
                gyro_bias=res.gyro_bias, innov=res.innovations)


def attitude_from_imu(t, gyro_rad_s, accel):
    """Per-sample camera attitude from a BODY-frame gyro+accel stream (Mahony).

    Plumbing for a future raw-gyro source (DJI Pro-cam / MyChron 6 2T IMU). Returns
    the ekf.AttitudeResult; use .pitch/.roll (rad) to drive a dynamic camera basis.
    NOT usable on the current XRK/RockSteady data (see module docstring).
    """
    return attitude_filter(t, gyro_rad_s, accel)


if __name__ == '__main__':
    import sys
    pq = sys.argv[1] if len(sys.argv) > 1 else 'data/session/xrk_0659.parquet'
    # raw (cleaned) GPS for comparison
    g = to_enu(clean_gps(load_xrk(pq)))
    t = g['t'].to_numpy(); E0 = g['E'].to_numpy(); N0 = g['N'].to_numpy()
    f = fuse_trajectory(pq)
    # jitter proxy = RMS of 2nd difference (curvature noise) of the path
    def jitter(E, N):
        return float(np.sqrt(np.mean(np.diff(E, 2) ** 2 + np.diff(N, 2) ** 2)))
    print(f"fused {len(f['t'])} samples")
    print(f"  GPS pos innovation RMS : {f['innov']['pos_rms_m']:.2f} m  "
          f"({f['innov']['n_gps_updates']} updates)")
    print(f"  extent raw   : {np.ptp(E0):.0f} x {np.ptp(N0):.0f} m")
    print(f"  extent fused : {np.ptp(f['E']):.0f} x {np.ptp(f['N']):.0f} m")
    print(f"  path jitter (RMS 2nd-diff)  raw {jitter(E0, N0):.4f} -> fused {jitter(f['E'], f['N']):.4f} m")
    print(f"  est yaw-gyro bias (end): {np.degrees(f['gyro_bias'][-1]):.3f} deg/s")
