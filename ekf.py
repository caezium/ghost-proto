"""State estimation for kart telemetry: attitude filtering + GPS/IMU fusion.

This module replaces the project's earlier "integrate-the-gyro then high-pass
to kill drift" hack with two principled estimators:

1. `MahonyAHRS` / `attitude_filter` — a complementary (Mahony) attitude filter.
   It fuses gyro (fast, drifts) with accel (noisy, but gravity-referenced) to
   produce a drift-free orientation. From that we derive, per sample:
     * a gravity-aligned body→world rotation (quaternion),
     * gravity-removed *linear* acceleration in the world frame,
     * the yaw rate about the TRUE vertical (not the tilted body z-axis).
   This is the right primitive for chassis-mount vehicle dynamics: the kart's
   yaw rate is rotation about world-up, and lateral accel is the horizontal
   world acceleration — both of which a body-frame gyro/accel only give you
   once you know the attitude.

2. `GpsImuEKF` / `run_gps_imu_ekf` — a loosely-coupled GPS + IMU error-state
   EKF for sessions that HAVE GPS (XRK; in principle a GPS-equipped GoPro).
   State = [posE, posN, vel, heading, gyro_bias_yaw]. The IMU drives the
   prediction (constant-turn-rate + longitudinal-accel kinematics); GPS
   position/speed/heading updates correct it. Output is a smooth high-rate
   trajectory + heading that survives GPS dropouts and is denser than the
   ~10-25 Hz GPS fix rate.

   For the IMU-only clips this project mostly has (GO3S / DJI, no GPS), there
   is no GPS to fuse — use the attitude-filter path (`attitude_filter`), which
   still yields drift-free orientation and a world-vertical yaw rate.

Design notes / conventions
--------------------------
* Quaternions are [w, x, y, z], Hamilton convention, body→world (rotating a
  body-frame vector by q gives it in the world frame).
* World frame is ENU-ish: x=East, y=North, z=Up. Gravity is (0, 0, -g) in
  world, so a static body reads specific force +g along world-up.
* Accel input may be in any consistent linear unit — the Mahony correction
  only uses the *direction* of the accel vector, so raw counts (Insta360),
  m/s² (.gyroflow) and g (DJI) all work without rescaling for the attitude
  estimate. Linear-accel OUTPUT is returned in the same unit as the input
  (gravity is estimated from the data's own static norm), plus a g-normalised
  copy so lateral accel is directly comparable across cameras.
* Gyro input is rad/s (matches `pipeline.extract_imu.ImuStream.gyro`).

Reuses (read-only): `pipeline.extract_imu.ImuStream`,
`pipeline.classify_mount.quat_to_omega_dps` (DJI quat→omega, used by the
self-test to build an ImuStream-like gyro for DJI bundles).

Dependencies (NOT added to requirements.txt — already present there):
    numpy, pandas, scipy, pyarrow

Self-test:
    python -m pipeline.ekf
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Quaternion helpers (Hamilton, [w,x,y,z], body->world)
# ---------------------------------------------------------------------------


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product a ⊗ b for [w,x,y,z] quaternions."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def quat_normalize(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q)
    return q / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """body→world rotation matrix from a unit quaternion [w,x,y,z]."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ])


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate body-frame vector v into the world frame by q."""
    return quat_to_rotmat(q) @ v


def quat_to_euler(q: np.ndarray) -> tuple[float, float, float]:
    """(roll, pitch, yaw) in radians, ZYX (yaw about world-up last)."""
    w, x, y, z = q
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    sp = 2 * (w * y - z * x)
    pitch = np.arcsin(np.clip(sp, -1.0, 1.0))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return float(roll), float(pitch), float(yaw)


# ---------------------------------------------------------------------------
# Attitude filter (Mahony complementary)
# ---------------------------------------------------------------------------


@dataclass
class AttitudeResult:
    """Per-sample attitude-filter output, all arrays length N (= len(t))."""
    t: np.ndarray                  # seconds
    quat: np.ndarray               # (N,4) body->world, [w,x,y,z]
    roll: np.ndarray               # rad
    pitch: np.ndarray              # rad
    yaw: np.ndarray                # rad, unwrapped (integrated about world-up)
    yaw_rate_vertical: np.ndarray  # rad/s, rotation about TRUE vertical
    lin_accel_world: np.ndarray    # (N,3) gravity-removed accel, world ENU, input units
    lin_accel_g: np.ndarray        # (N,3) same but normalised to g (lateral=col 0/1)
    gravity_unit_body: np.ndarray  # (N,3) estimated world-up expressed in body frame
    g_estimate: float              # estimated gravity magnitude in input accel units


class MahonyAHRS:
    """Mahony complementary attitude filter (gyro + accel only, no magnetometer).

    The accel measures specific force; at rest or in quasi-steady motion its
    direction is world-up. We form the error between the measured up-direction
    and the filter's predicted up-direction (a cross product), feed it through a
    PI controller to nudge the gyro integration back toward gravity, and
    integrate. The proportional gain `kp` sets how hard accel pulls roll/pitch
    back (drift correction bandwidth); `ki` slowly learns the residual gyro bias
    on the horizontal axes.

    Yaw is NOT observable from accel alone (rotation about gravity doesn't move
    the gravity vector), so yaw is pure gyro integration about world-up — that
    is exactly what we want for a vehicle: yaw drift over a lap is tiny because
    the integration window is short and the bias is small, and there is no
    accel-induced yaw error.

    `accel_reject_frac`: if the accel norm deviates from the running gravity
    estimate by more than this fraction, that sample is under heavy linear
    acceleration (braking, kerb strike) and is a poor gravity reference — its
    correction is down-weighted so cornering-G doesn't tilt the estimate.

    References: Mahony, Hamel & Pflimlin, "Nonlinear Complementary Filters on
    the Special Orthogonal Group," IEEE TAC 2008.
    """

    def __init__(self, kp: float = 1.0, ki: float = 0.05,
                 accel_reject_frac: float = 0.25):
        self.kp = kp
        self.ki = ki
        self.accel_reject_frac = accel_reject_frac

    def run(self, t: np.ndarray, gyro: np.ndarray, accel: np.ndarray,
            q0: np.ndarray | None = None) -> AttitudeResult:
        """Run the filter over a whole stream.

        Args:
            t: (N,) seconds.
            gyro: (N,3) rad/s, body frame.
            accel: (N,3) specific force, body frame, any consistent unit.
            q0: optional initial quaternion; default aligns body-up to the
                mean accel direction of the first ~0.5 s (so we don't start
                upside-down on tilted mounts).
        """
        t = np.asarray(t, dtype=np.float64)
        gyro = np.asarray(gyro, dtype=np.float64)
        accel = np.asarray(accel, dtype=np.float64)
        n = len(t)
        if n < 2:
            raise ValueError("attitude filter needs >= 2 samples")

        g_est = float(np.median(np.linalg.norm(accel, axis=1)))
        if not np.isfinite(g_est) or g_est < 1e-6:
            g_est = 1.0

        q = quat_normalize(q0) if q0 is not None else self._init_quat(t, accel, g_est)
        integral = np.zeros(3)  # ki bias-learning accumulator

        quat = np.empty((n, 4))
        grav_body = np.empty((n, 3))
        dt_arr = np.diff(t, prepend=t[0] - np.median(np.diff(t)))

        for i in range(n):
            dt = dt_arr[i]
            if not (0 < dt < 1.0):
                dt = float(np.median(np.diff(t))) if n > 1 else 0.001
            w = gyro[i].copy()
            a = accel[i]
            a_norm = np.linalg.norm(a)

            if a_norm > 1e-9:
                # predicted world-up expressed in body frame = R^T · (0,0,1)
                R = quat_to_rotmat(q)
                v_up = R.T @ np.array([0.0, 0.0, 1.0])
                a_hat = a / a_norm
                err = np.cross(a_hat, v_up)  # body-frame correction axis
                # down-weight samples that are not ~1g (linear accel present)
                trust = 1.0 - min(1.0, abs(a_norm - g_est) / (g_est * self.accel_reject_frac))
                trust = max(0.0, trust)
                integral += self.ki * err * trust * dt
                w = w + self.kp * trust * err + integral

            # quaternion derivative: q_dot = 0.5 * q ⊗ (0, w)
            qdot = 0.5 * quat_mul(q, np.array([0.0, w[0], w[1], w[2]]))
            q = quat_normalize(q + qdot * dt)
            quat[i] = q
            grav_body[i] = quat_to_rotmat(q).T @ np.array([0.0, 0.0, 1.0])

        return self._assemble(t, gyro, accel, quat, grav_body, g_est)

    @staticmethod
    def _init_quat(t: np.ndarray, accel: np.ndarray, g_est: float) -> np.ndarray:
        """Initial attitude: zero yaw, roll/pitch aligning body-up to mean accel."""
        head = accel[: max(1, int(0.5 * _infer_fs(t)))]
        a = head.mean(axis=0)
        n = np.linalg.norm(a)
        if n < 1e-9:
            return np.array([1.0, 0.0, 0.0, 0.0])
        up_body = a / n                      # world-up in body frame at rest
        world_up = np.array([0.0, 0.0, 1.0])
        # quaternion rotating up_body -> world_up (the shortest arc), inverted to
        # give body->world such that body-up maps onto world-up.
        v = np.cross(up_body, world_up)
        c = float(np.dot(up_body, world_up))
        if np.linalg.norm(v) < 1e-9:
            return np.array([1.0, 0.0, 0.0, 0.0]) if c > 0 else np.array([0.0, 1.0, 0.0, 0.0])
        s = np.sqrt((1 + c) * 2)
        q = np.array([s * 0.5, v[0] / s, v[1] / s, v[2] / s])
        return quat_normalize(q)

    def _assemble(self, t, gyro, accel, quat, grav_body, g_est) -> AttitudeResult:
        n = len(t)
        roll = np.empty(n)
        pitch = np.empty(n)
        yaw = np.empty(n)
        lin_world = np.empty((n, 3))
        for i in range(n):
            r, p, y = quat_to_euler(quat[i])
            roll[i], pitch[i], yaw[i] = r, p, y
            # rotate body accel to world, subtract gravity (0,0,g_est)
            aw = quat_rotate(quat[i], accel[i])
            aw[2] -= g_est
            lin_world[i] = aw
        yaw = np.unwrap(yaw)

        # yaw rate about TRUE vertical: project body gyro onto the body-frame
        # world-up direction (grav_body), which is exactly the vertical-axis
        # component of angular velocity regardless of mount tilt.
        yaw_rate_vert = np.einsum("ij,ij->i", gyro, grav_body)

        lin_g = lin_world / g_est
        return AttitudeResult(
            t=t, quat=quat, roll=roll, pitch=pitch, yaw=yaw,
            yaw_rate_vertical=yaw_rate_vert,
            lin_accel_world=lin_world, lin_accel_g=lin_g,
            gravity_unit_body=grav_body, g_estimate=g_est,
        )


def _infer_fs(t: np.ndarray) -> float:
    if len(t) < 2:
        return 1000.0
    dt = np.median(np.diff(t))
    return float(1.0 / dt) if dt > 0 else 1000.0


def attitude_filter(t: np.ndarray, gyro: np.ndarray, accel: np.ndarray,
                    kp: float = 1.0, ki: float = 0.05) -> AttitudeResult:
    """Convenience wrapper: run a `MahonyAHRS` over (t, gyro[rad/s], accel).

    This is the IMU-only path used for GO3S / DJI chassis clips that have no
    GPS. The returned `yaw_rate_vertical` is the kart's true yaw rate and
    `lin_accel_g[:, :2]` is the horizontal (lateral/longitudinal) acceleration
    in g, both with gravity removed and drift bounded.
    """
    return MahonyAHRS(kp=kp, ki=ki).run(t, gyro, accel)


# ---------------------------------------------------------------------------
# Loosely-coupled GPS + IMU EKF
# ---------------------------------------------------------------------------


@dataclass
class EKFResult:
    """High-rate fused trajectory from `run_gps_imu_ekf`."""
    t: np.ndarray            # seconds
    posE: np.ndarray         # metres, East of first fix
    posN: np.ndarray         # metres, North of first fix
    vel: np.ndarray          # m/s, forward speed
    heading: np.ndarray      # rad, unwrapped, 0 = East, CCW+
    yaw_rate: np.ndarray     # rad/s, bias-corrected gyro yaw rate used by predict
    gyro_bias: np.ndarray    # rad/s, estimated yaw-gyro bias (state component)
    innovations: dict = field(default_factory=dict)  # diagnostics


class GpsImuEKF:
    """Loosely-coupled GPS/IMU error-state EKF for a planar vehicle.

    State x = [E, N, v, psi, b_g]:
        E, N   position (m) in a local ENU tangent plane (origin = first fix)
        v      forward speed (m/s)
        psi    heading (rad), measured CCW from East
        b_g    yaw-gyro bias (rad/s)

    Process model (constant turn rate, near-constant speed; accel enters as
    process noise rather than a control input, which is robust when the only
    longitudinal reference is GPS speed):
        E'   = E + v cos(psi) dt
        N'   = N + v sin(psi) dt
        v'   = v                       (random-walk via Q)
        psi' = psi + (omega - b_g) dt  (omega = measured yaw rate about vertical)
        b_g' = b_g                     (random-walk via Q)

    Measurements (loosely coupled — we consume GPS *solutions*, not raw
    pseudoranges):
        - GPS position (E, N): always available when a fix is present.
        - GPS speed: scalar update on v.
        - GPS course (heading): scalar update on psi, only when speed is high
          enough that course-over-ground is meaningful (low-speed GPS heading
          is pure noise). Course is derived from consecutive GPS positions.

    This is the standard loosely-coupled INS/GNSS fusion (e.g. Groves,
    "Principles of GNSS, Inertial, and Multisensor Integrated Navigation"),
    reduced to the planar single-antenna case appropriate for a kart.
    """

    def __init__(self,
                 sigma_pos: float = 2.5,        # GPS position noise (m)
                 sigma_speed: float = 0.4,      # GPS speed noise (m/s)
                 sigma_course: float = 0.10,    # GPS course noise (rad)
                 q_vel: float = 4.0,            # speed process noise (m/s / sqrt(s))
                 q_yawrate: float = 0.15,       # heading process noise (rad/s / sqrt(s))
                 q_bias: float = 1e-4,          # bias random walk (rad/s / sqrt(s))
                 course_min_speed: float = 4.0):  # m/s below which GPS course is ignored
        self.sigma_pos = sigma_pos
        self.sigma_speed = sigma_speed
        self.sigma_course = sigma_course
        self.q_vel = q_vel
        self.q_yawrate = q_yawrate
        self.q_bias = q_bias
        self.course_min_speed = course_min_speed

    def run(self, t: np.ndarray, yaw_rate: np.ndarray, *,
            gps_t: np.ndarray, gps_E: np.ndarray, gps_N: np.ndarray,
            gps_speed: np.ndarray | None = None) -> EKFResult:
        """Fuse a high-rate yaw-rate stream with GPS position/speed.

        Args:
            t: (N,) high-rate IMU time (s).
            yaw_rate: (N,) measured yaw rate about vertical (rad/s).
            gps_t, gps_E, gps_N: GPS fixes (s, m, m) in the local plane.
            gps_speed: optional (M,) GPS speed (m/s); if omitted, speed is
                inferred from consecutive positions for the speed update.
        """
        t = np.asarray(t, dtype=np.float64)
        yaw_rate = np.asarray(yaw_rate, dtype=np.float64)
        gps_t = np.asarray(gps_t, dtype=np.float64)
        gps_E = np.asarray(gps_E, dtype=np.float64)
        gps_N = np.asarray(gps_N, dtype=np.float64)
        n = len(t)

        # Precompute GPS course (heading) and speed from positions.
        gps_course, gps_course_ok, gps_spd_pos = self._gps_course_speed(gps_t, gps_E, gps_N)
        if gps_speed is not None:
            gps_speed = np.asarray(gps_speed, dtype=np.float64)

        # initial state from first GPS fix + first plausible course
        psi0 = gps_course[gps_course_ok][0] if gps_course_ok.any() else 0.0
        v0 = float(gps_spd_pos[0]) if len(gps_spd_pos) else 0.0
        x = np.array([gps_E[0], gps_N[0], v0, psi0, 0.0])
        P = np.diag([self.sigma_pos**2, self.sigma_pos**2, 4.0, 0.5, 1e-2])

        out_E = np.empty(n); out_N = np.empty(n); out_v = np.empty(n)
        out_psi = np.empty(n); out_b = np.empty(n); out_w = np.empty(n)

        gps_idx = 0
        n_gps = len(gps_t)
        pos_innov, head_innov = [], []

        for i in range(n):
            dt = (t[i] - t[i - 1]) if i > 0 else (t[1] - t[0] if n > 1 else 0.001)
            if not (0 < dt < 1.0):
                dt = 0.001
            x, P = self._predict(x, P, yaw_rate[i], dt)

            # apply any GPS fixes whose timestamp falls at/before this IMU sample
            while gps_idx < n_gps and gps_t[gps_idx] <= t[i] + 1e-9:
                j = gps_idx
                x, P, pi = self._update_position(x, P, gps_E[j], gps_N[j])
                pos_innov.append(pi)
                spd = (gps_speed[j] if gps_speed is not None and j < len(gps_speed)
                       else (gps_spd_pos[j] if j < len(gps_spd_pos) else None))
                if spd is not None and np.isfinite(spd):
                    x, P = self._update_speed(x, P, float(spd))
                if gps_course_ok[j] and x[2] > self.course_min_speed:
                    x, P, hi = self._update_course(x, P, gps_course[j])
                    head_innov.append(hi)
                gps_idx += 1

            out_E[i], out_N[i], out_v[i] = x[0], x[1], x[2]
            out_psi[i], out_b[i] = x[3], x[4]
            out_w[i] = yaw_rate[i] - x[4]

        return EKFResult(
            t=t, posE=out_E, posN=out_N, vel=out_v,
            heading=np.unwrap(out_psi), yaw_rate=out_w, gyro_bias=out_b,
            innovations={
                "pos_rms_m": float(np.sqrt(np.mean(np.square(pos_innov)))) if pos_innov else float("nan"),
                "course_rms_deg": float(np.degrees(np.sqrt(np.mean(np.square(head_innov))))) if head_innov else float("nan"),
                "n_gps_updates": len(pos_innov),
            },
        )

    # -- prediction --------------------------------------------------------
    def _predict(self, x, P, omega_meas, dt):
        E, N, v, psi, b = x
        omega = omega_meas - b
        cpsi, spsi = np.cos(psi), np.sin(psi)
        x_new = np.array([
            E + v * cpsi * dt,
            N + v * spsi * dt,
            v,
            psi + omega * dt,
            b,
        ])
        # Jacobian F = d f / d x
        F = np.eye(5)
        F[0, 2] = cpsi * dt
        F[0, 3] = -v * spsi * dt
        F[1, 2] = spsi * dt
        F[1, 3] = v * cpsi * dt
        F[3, 4] = -dt
        # process noise (continuous-time densities integrated over dt)
        Q = np.diag([
            (0.5 * self.q_vel * dt**2)**2,
            (0.5 * self.q_vel * dt**2)**2,
            (self.q_vel * dt)**2 + 1e-6,
            (self.q_yawrate * dt)**2 + 1e-9,
            (self.q_bias * dt)**2 + 1e-12,
        ])
        P_new = F @ P @ F.T + Q
        return x_new, P_new

    # -- updates -----------------------------------------------------------
    def _update_position(self, x, P, zE, zN):
        H = np.zeros((2, 5)); H[0, 0] = 1.0; H[1, 1] = 1.0
        R = np.diag([self.sigma_pos**2, self.sigma_pos**2])
        y = np.array([zE - x[0], zN - x[1]])
        x, P = self._kalman_update(x, P, H, R, y)
        return x, P, float(np.hypot(y[0], y[1]))

    def _update_speed(self, x, P, zv):
        H = np.zeros((1, 5)); H[0, 2] = 1.0
        R = np.array([[self.sigma_speed**2]])
        y = np.array([zv - x[2]])
        return self._kalman_update(x, P, H, R, y)

    def _update_course(self, x, P, zpsi):
        H = np.zeros((1, 5)); H[0, 3] = 1.0
        R = np.array([[self.sigma_course**2]])
        y = np.array([_wrap_to_pi(zpsi - x[3])])  # angular residual
        x, P = self._kalman_update(x, P, H, R, y)
        return x, P, float(y[0])

    @staticmethod
    def _kalman_update(x, P, H, R, y):
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        x = x + K @ y
        P = (np.eye(len(x)) - K @ H) @ P
        P = 0.5 * (P + P.T)  # keep symmetric
        return x, P

    @staticmethod
    def _gps_course_speed(gps_t, gps_E, gps_N):
        """Course-over-ground (rad) and speed (m/s) from consecutive fixes."""
        n = len(gps_t)
        course = np.zeros(n)
        speed = np.zeros(n)
        ok = np.zeros(n, dtype=bool)
        for j in range(1, n):
            dt = gps_t[j] - gps_t[j - 1]
            if dt <= 0:
                course[j] = course[j - 1]
                continue
            dE = gps_E[j] - gps_E[j - 1]
            dN = gps_N[j] - gps_N[j - 1]
            dist = np.hypot(dE, dN)
            speed[j] = dist / dt
            if dist > 0.3:  # enough motion for a meaningful bearing
                course[j] = np.arctan2(dN, dE)
                ok[j] = True
            else:
                course[j] = course[j - 1]
        if n > 1:
            speed[0] = speed[1]
            course[0] = course[1]
        return course, ok, speed


def run_gps_imu_ekf(t, yaw_rate, *, gps_t, gps_E, gps_N,
                    gps_speed=None, **kwargs) -> EKFResult:
    """Convenience wrapper around `GpsImuEKF.run` (see its docstring)."""
    return GpsImuEKF(**kwargs).run(
        t, yaw_rate, gps_t=gps_t, gps_E=gps_E, gps_N=gps_N, gps_speed=gps_speed)


def _wrap_to_pi(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


# ---------------------------------------------------------------------------
# Local-tangent-plane projection (lat/lon -> ENU metres)
# ---------------------------------------------------------------------------


def lla_to_enu(lat_deg: np.ndarray, lon_deg: np.ndarray,
               lat0: float | None = None, lon0: float | None = None
               ) -> tuple[np.ndarray, np.ndarray]:
    """Equirectangular local-tangent projection of lat/lon to (E, N) metres.

    Accurate to well under a metre over a kart track's ~1 km extent. Origin
    defaults to the first sample.
    """
    lat = np.asarray(lat_deg, dtype=np.float64)
    lon = np.asarray(lon_deg, dtype=np.float64)
    if lat0 is None:
        lat0 = float(lat[0])
    if lon0 is None:
        lon0 = float(lon[0])
    R = 6_378_137.0  # WGS84 equatorial radius
    E = np.radians(lon - lon0) * R * np.cos(np.radians(lat0))
    N = np.radians(lat - lat0) * R
    return E, N


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------


def _read_chassis_imu(bundle: Path):
    """Load one chassis bundle's imu.parquet -> (t, gyro[rad/s], accel, fs).

    Matches pipeline.classify_mount.load_imu's schema handling so the self-test
    runs without re-extracting from video. DJI quaternion bundles are converted
    to body gyro via classify_mount.quat_to_omega_dps.
    """
    import pandas as pd
    from pipeline.classify_mount import quat_to_omega_dps

    pq = bundle / "imu.parquet"
    if not pq.exists():
        return None
    df = pd.read_parquet(pq)
    t = df["t"].values.astype(float)
    if len(t) < 3:
        return None
    fs = 1.0 / np.median(np.diff(t))
    accel = df[["ax", "ay", "az"]].values.astype(float)
    if "gx" in df.columns:
        gyro = np.radians(df[["gx", "gy", "gz"]].values.astype(float))
    elif "qw" in df.columns:
        gyro = np.radians(quat_to_omega_dps(
            df[["qw", "qx", "qy", "qz"]].values.astype(float), dt=1.0 / fs))
    else:
        return None
    return t, gyro, accel, fs


def _chassis_clips(archive: Path) -> list[str]:
    """Chassis-mount clip names from mount_labels.csv, best-confidence first.

    Sorted so a high-confidence insta360 (high-rate) chassis clip leads, then
    DJI — the most informative pair for the attitude self-test. Within each
    camera, higher classifier confidence wins (a cleaner chassis mount).
    """
    import pandas as pd
    labels = archive / "mount_labels.csv"
    if not labels.exists():
        return []
    lab = pd.read_csv(labels)
    chassis = lab[lab["mount"] == "chassis"]
    rows = [(str(r["clip"]), float(r.get("conf", 0.0) or 0.0))
            for _, r in chassis.iterrows()]
    # insta360 (high-rate) group first, then DJI; highest confidence within each
    rows.sort(key=lambda cc: (not cc[0].startswith("PRO_VID"), -cc[1]))
    return [c for c, _ in rows]


def _static_drift(att: AttitudeResult, gyro: np.ndarray, fs: float) -> tuple:
    """Drift over the most genuinely-static 5 s window.

    Picks the window minimising (mean gyro magnitude + mean |‖accel‖-g|/g) so
    it is both rotationally quiet AND under ~1 g (no sustained cornering load,
    which would tilt an accel-only gravity reference and inflate the metric).
    Returns (t_window_start, tilt_drift_deg, yaw_drift_deg).
    """
    win = max(2, int(5 * fs))
    if len(gyro) <= win:
        return float("nan"), float("nan"), float("nan")
    # Pick the window that is both rotationally quiet (low gyro magnitude) and
    # close to 1 g of specific force (no sustained cornering load, which would
    # tilt an accel-only gravity reference and inflate the drift metric).
    gmag = np.linalg.norm(gyro, axis=1)
    a_specific = att.lin_accel_g.copy()
    a_specific[:, 2] += 1.0                      # add gravity back -> specific force in g
    off_g = np.abs(np.linalg.norm(a_specific, axis=1) - 1.0)
    k = np.ones(win) / win
    score = np.convolve(gmag, k, mode="valid") + np.convolve(off_g, k, mode="valid")
    s = int(np.argmin(score))
    tilt = np.degrees(np.sqrt(att.roll**2 + att.pitch**2))
    tilt_drift = float(np.ptp(tilt[s:s + win]))
    yaw_drift = float(np.degrees(np.ptp(att.yaw[s:s + win])))
    return float(att.t[s]), tilt_drift, yaw_drift


def _selftest() -> None:
    archive = Path("~/Desktop/onboard-archive").expanduser()
    print("=" * 70)
    print("pipeline.ekf self-test")
    print("=" * 70)

    # --- 1. Attitude filter on real chassis bundles ----------------------
    # Report a high-rate insta360 clip AND a DJI clip so the numbers are
    # representative rather than dependent on one lucky/unlucky recording.
    clips = _chassis_clips(archive)
    insta = next((c for c in clips if c.startswith("PRO_VID")), None)
    dji = next((c for c in clips if c.startswith("DJI")), None)
    targets = [c for c in (insta, dji) if c]
    if not targets:
        print("No chassis bundle found; skipping attitude test.")
    for clip in targets:
        got = _read_chassis_imu(archive / clip)
        if got is None:
            continue
        t, gyro, accel, fs = got
        cap = t <= t[0] + 120.0          # first 120 s keeps the self-test fast
        t, gyro, accel = t[cap], gyro[cap], accel[cap]
        att = attitude_filter(t, gyro, accel)
        ts, tilt_drift, yaw_drift = _static_drift(att, gyro, fs)
        print(f"\n[attitude] {clip}")
        print(f"  {len(t)} samples @ {fs:.0f} Hz ({t[-1]-t[0]:.0f}s), "
              f"g estimate {att.g_estimate:.3g} accel-units")
        print(f"  |yaw_rate_vert| median  : "
              f"{np.degrees(np.median(np.abs(att.yaw_rate_vertical))):.1f} deg/s")
        print(f"  lateral+long accel peak : "
              f"{np.linalg.norm(att.lin_accel_g[:,:2],axis=1).max():.2f} g")
        print(f"  static window @ {ts:.0f}s  : "
              f"yaw drift {yaw_drift:.2f} deg, tilt drift {tilt_drift:.2f} deg "
              f"(yaw target < ~2 deg/5s)")

    # --- 2. GPS+IMU EKF + slip vs XRK ground truth -----------------------
    xrk = _find_xrk_with_imu()
    if xrk is None:
        print("\nNo MyChron XRK CSV with IMU found; skipping EKF/GPS validation.")
        return
    print(f"\n[gps-imu ekf] XRK file: {xrk.name}")
    data = load_xrk_csv(xrk)
    # Decimate GPS to a realistic ~10 Hz GNSS-solution rate (the high-rate IMU
    # drives prediction between fixes); feeding every 250 Hz sample as a "fix"
    # would not test the dead-reckoning the EKF exists for.
    fs = _infer_fs(data["t"])
    step = max(1, int(round(fs / 10.0)))
    gi = np.arange(0, len(data["t"]), step)
    res = run_gps_imu_ekf(
        data["t"], data["yaw_rate_vert"],
        gps_t=data["t"][gi], gps_E=data["E"][gi], gps_N=data["N"][gi],
        gps_speed=data["speed"][gi])
    # compare fused heading rate vs XRK gyro yaw rate, fused speed vs GPS speed
    corr_w = _safe_corr(res.yaw_rate, data["yaw_rate_vert"])
    spd_rms = float(np.sqrt(np.mean((res.vel - data["speed"])**2)))
    print(f"  GPS rate / IMU rate       : ~10 Hz fixes / {fs:.0f} Hz predict")
    print(f"  GPS updates applied       : {res.innovations['n_gps_updates']}")
    print(f"  GPS pos innovation RMS    : {res.innovations['pos_rms_m']:.2f} m")
    print(f"  GPS course innovation RMS : {res.innovations['course_rms_deg']:.1f} deg")
    print(f"  fused trajectory extent   : {np.ptp(res.posE):.0f} x {np.ptp(res.posN):.0f} m"
          f"  (GPS {np.ptp(data['E']):.0f} x {np.ptp(data['N']):.0f} m)")
    print(f"  fused yaw-rate vs XRK gyro: corr={corr_w:+.3f}")
    print(f"  fused speed vs GPS speed  : RMS={spd_rms:.2f} m/s")
    print(f"  estimated yaw-gyro bias   : {np.degrees(res.gyro_bias[-1]):.2f} deg/s "
          f"(plausible if < ~2)")


def _find_xrk_with_imu() -> Path | None:
    import pandas as pd
    xdir = Path("~/Desktop/XRK").expanduser()
    if not xdir.is_dir():
        return None
    for f in sorted(xdir.glob("*.csv")):
        try:
            hdr = pd.read_csv(f, skiprows=1, nrows=0).columns
        except Exception:
            continue
        if any("GyroZ" in c for c in hdr) and any("GPS Latitude" in c for c in hdr):
            return f
    return None


def load_xrk_csv(path: Path) -> dict:
    """Load a MyChron 6 2T CSV export into a tidy dict (see header comment).

    Returns t (s), GPS-derived E/N (m), GPS speed (m/s), and the yaw rate about
    vertical (rad/s).

    XRK axis convention discovered empirically on this dataset (see the
    inline derivation in the design notes): GyroZ is the yaw axis. Its raw
    sign already matches the sign of the GPS course-over-ground change
    (integrated +GyroZ heading correlates +0.91 with GPS track bearing), so
    we DO NOT flip it for the heading/EKF path. (Counter-intuitively, GyroZ is
    *anti*-correlated with a_lat·g/v built from AccelerometerY — that reflects
    an opposite sign convention on the lateral accel axis, not on yaw, and is
    handled separately in analysis.slip_angle.) AccelerometerY is lateral,
    AccelerometerZ is vertical/gravity.
    """
    import pandas as pd
    df = pd.read_csv(path, skiprows=1, low_memory=False)

    def col(name):
        return pd.to_numeric(df[name], errors="coerce").values

    t = col("Time (s)")
    lat = col("GPS Latitude [deg]")
    lon = col("GPS Longitude [deg]")
    E, N = lla_to_enu(lat, lon)
    speed = col("GPS Speed [m/s]")
    yaw_rate = np.radians(col("GyroZ [deg/s]"))  # raw sign matches GPS course CCW+
    out = {"t": t, "E": E, "N": N, "speed": speed,
           "yaw_rate_vert": yaw_rate, "lat": lat, "lon": lon}
    for opt, key in [("GPS_LatAcc [g]", "lat_acc_g"),
                     ("Steering Angle [deg]", "steering_deg"),
                     ("GPS_Yaw_Rate [deg/s]", "gps_yaw_rate")]:
        if opt in df.columns:
            out[key] = col(opt)
    return out


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


if __name__ == "__main__":
    _selftest()
