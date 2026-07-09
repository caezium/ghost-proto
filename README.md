# Ghost-overlay prototype (standalone tool)

Renders a **3D translucent ghost kart + dual racing lines** composited into real DJI
onboard footage, driven by AiM MyChron (XRK) GPS+IMU. The ghost is the **fastest clean
lap of the session**; the hero is the lap in the video. Answers the §4 question: *does the
line/ghost land in the right place?*

Output: `out/ghost_overlay.mp4`. One command: `./run_all.sh`. Live calibration: `align_ui.py`.

**Control panel (recommended):** `~/miniconda3/bin/python app.py` → open http://localhost:8765 —
session/video picker, run/choose pipeline steps, edit config, live-preview any debug frame (in-process,
~instant), and play the result. Stdlib-only, no extra deps.

### Switching session / video (in the panel)
1. **Session pairing** card: pick an **Onboard video (DJI)** and **Telemetry (XRK)** — all clips/files on disk are listed with date/duration.
2. **Analyze** — extracts the XRK, detects laps from GPS, extracts the DJI IMU, and auto-computes the sync offset (~20 s first time per clip). Pair clips + telemetry from the *same session* (the date/time labels help).
3. Pick **Hero lap** (the one you'll watch) and **Ghost lap** (defaults to the fastest), then **Apply** — builds the ghost + re-extracts frames.
4. **Render overlay** → **Encode video**, then play.

### Config reference (hover any label in the panel for this)
| key | what it does / how to change |
|---|---|
| `offset` | time sync (`video=xrk+offset`). Auto-set by Analyze; nudge ±0.1 if ghost leads/lags. |
| `hfov` | camera field-of-view (deg). RockSteady ≈115, RockSteady-OFF ≈145. Widen/narrow so the line spans the track. |
| `yaw` | left/right aim vs kart heading. NEGATIVE aims right (inward / left-side mount). Shift if ghost sits off to one side. |
| `pitch` | up/down tilt. NEGATIVE drops the horizon / lifts the line. More negative if the ghost floats above the road. |
| `cam_h` | effective camera height (m). HIGHER pushes the line/ghost DOWN onto the tarmac. |
| `roll` | rotate if the overlay looks tilted. |
| `model` | `fisheye` (action cams) or `pinhole`. `k1`/`k2` = fisheye distortion (advanced, leave 0). |
| `ghost_mode` | `chase` = ghost a fixed distance ahead on the fast line; `distance` = ghost at your exact track position (line compare). |
| `ghost_lead_m` | chase mode: metres ahead the ghost kart sits. |
| `look` | how far ahead (m) to draw the racing line. |
| `fwd`/`left` | mount offset on the kart (`left+` = left/radiator side). |

**Tune order:** offset → hfov → yaw → pitch+cam_h → roll → ghost_lead_m. Save → Preview a frame → repeat.

## CURRENT PAIRING (after the corrupt-file fix — see ROUND 3 in memory)
The original hero **XRK 0665 is corrupt** (36.8% valid GPS; bogus MyChron lap markers). Re-paired to
healthy data: **hero onboard = `DJI_20260527172638_0010_D.MP4`** (RockSteady, 657 s on-track) **↔
telemetry = `xrk_0659`** (100% GPS, 10 clean laps). Hero=lap5, ghost=lap10 (54.70 s, fastest) — same file,
so 1–2 m aligned, no registration. Sync offset 34.7 s. Laps are detected from GPS (`lap_detect.py`), NOT the
corrupt MyChron markers. RockSteady is fine because we use *XRK* pose, not camera gyro (and it doesn't lock
the horizon). Calib (params.json): fisheye `hfov115 pitch-8 yaw-5 cam_h0.95`. Result: ghost on the racing line
through straights and corners, visible in **550/556 frames**.

## (Historical) original data — May 28, RockSteady-OFF clip
- Video: `DJI_20260528141703_0015_D.MP4` (only RockSteady-OFF clip; 1080p50; no GPS/gyro).
- Hero telemetry: `HR   70_GCIC_a_0665.xrk` — **later found corrupt; replaced (see above).**
- Ghost: auto-hunted **fastest clean lap across the whole GCIC_05_2728 session** → `0655 lap5 = 52.91s`
  (hero `0665 lap1 = 57.77s`, so a ~5 s faster reference).

## Pipeline (`run_all.sh`)
1. `xrk_extract.py` — hero XRK → parquet (libxrk: GPS, GPS_Yaw_Rate, accel, quality).
2. `dji_imu_csv.py` — DJI gravity/accel (pyosmogps, py3.9) for sync.
3. `sync.py` — accel cross-correlation → **offset 48.9 s**.
4. `extract_session.py` + `lap_hunt.py` — extract all 7 session XRKs, use MyChron lap markers to find the
   **fastest clean lap**, convert to the hero ENU frame, **register** it onto the hero (translation-only ICP)
   to remove inter-lap GPS bias (measured **16.5 m**!), smooth the line → `data/ghost_lap.npz`.
5. ffmpeg — flying-lap frames (video 57.8–115.6 s (clean lap1), 10 fps, 960×540).
6. `ghost_render.py` — per frame: camera pose = GPS pos + heading + mount offset; **fisheye** projection
   (`camera.py`); draw hero line (cyan) + ghost fast line (magenta) + translucent 3D ghost kart + shadow.
   Ghost is **spatially** distance-synced: nearest point on the fast line to the hero, then `ghost_lead_m` ahead.
7. ffmpeg — frames + source audio → mp4.

`telemetry.py` clean GPS/ENU/heading · `camera.py` pinhole+fisheye+mount (unit-tested) · `params.py` shared calibration.

## What improved this round
- **Fisheye lens model** (equidistant + poly) replaces pinhole → the line/ghost seat on the tarmac through
  straights and corners instead of drifting to the horizon. Calibrated: `hfov 145, pitch -10, cam_h 0.8, yaw 3, left 0.35`.
- **Real fastest-lap ghost** (auto-hunt across the session) with **GPS-bias registration** — directly the
  "centerline-snap" GPS strategy: a per-lap rigid registration that removed a 16.5 m inter-session offset.
- **Manual nudge/align UI** (`align_ui.py`) — live sliders for sync + mount + lens on a scrubbable frame;
  SAVE writes `params.json` that the batch renderer reads. The F1 "align by hand" step.

## Honest accuracy (§4 verdict, updated)
On clean straights the hero line, ghost fast line, and 3D ghost kart sit on the tarmac and agree well.
**The residual error is now GPS, not the model:** MyChron GPS this session is ~7 m (pDOP ~5.7). After global
bias removal, **per-point error of several metres remains**, so at transitions the ghost can sit a kart-width
off to one side or round a corner early. Ghost is in-frame ~53% of the lap (it leads, so it exits corners).

**Verdict unchanged but better-supported:** the method works end-to-end; absolute line placement is still not
within half a kart width **because of GPS noise**, not lens/pose/sync. Next levers, in order: (a) tighter
centerline-snap that smooths each lap laterally onto a session-averaged centerline (needs the multi-lap set we
now have); (b) the nudge UI to hand-correct per-corner; (c) better GPS. Lens dewarp + mount are no longer the
bottleneck.

## Accuracy & calibration tooling (revive pass)
New, standalone modules — all keep the working pipeline intact (live params and the
551/556-frame ghost are unchanged):

- **`metric.py`** — regression metric. Scores the fraction of the projected racing
  line that lands on detected tarmac over a lap-spanning set of frames, so any
  calibration / registration / fusion change is MEASURABLE.
  `python metric.py [--register] [--baseline f.json] [--compare f.json]`.
  Current baseline: **line-on-track = 0.811** (saved to `out/metric_baseline.json`).
- **`registration.py`** — per-corner GPS-bias correction. Builds a session-averaged
  centerline from every clean lap in `data/session/xrk_*.parquet` and snaps a lap
  LATERALLY onto it per-corner (replaces `lap_hunt`'s single global dx/dy). Wired
  into `build_ghost.py` and `render.build_interp(register=True)`. Auto-enabled only
  for CROSS-FILE ghost pairings; auto-disabled for the same-file live default (where
  snapping toward the multi-lap median measurably *hurts* — verified via the metric).
- **`fusion.py` + `ekf.py`** — loosely-coupled GPS+IMU EKF (adapted standalone from
  the kart-telemetry-experiment pipeline). Opt-in `build_interp(fuse=True)`. NOT the
  default: on this 100 Hz / 100 %-GPS XRK a 9-tap moving average is ~5x smoother and
  the noisy `GPS_Yaw_Rate` makes dead-reckoning worse on RMS — fusion only helps
  sparse-GPS / dropout sessions. Dynamic camera pitch/roll is BLOCKED (no body IMU
  on the XRK; the DJI IMU is post-RockSteady); `attitude_from_imu` is plumbed and
  ready for a future raw-gyro (Pro-cam) or MyChron 6 2T pairing.
- **`lenscal.py`** — one-time fisheye lens calibration. `fit_intrinsics(rays,pixels)`
  least-squares fits real f, cx, cy, k1, k2 (self-test recovers known intrinsics to
  <0.2 px); `from_checkerboard()` for a calibration recording; `bake_to_params()`
  writes them so the renderer uses real intrinsics instead of the `hfov`-as-focal
  hack (`camera.CamModel` now accepts explicit `f/cx/cy`). **STILL OPEN: needs a
  calibration recording or manual correspondences — no target on disk yet.**
- **`autocal.py`** — lens↔pose degeneracy removed: hfov bound tightened to 100–155°,
  the FOV prior strengthened, a hard `assert_sane` gate refuses to save a degenerate
  fit (the old `params.json.bak-auto` hfov=200 is now rejected), and hfov is dropped
  from the fit when a real lens `f` is baked.

Debug / superseded scripts archived (not deleted) under **`scratch/`** (see its README).

## Run
```bash
cd ~/Desktop/ghost-proto && ./run_all.sh        # full pipeline -> out/ghost_overlay.mp4
~/miniconda3/bin/python align_ui.py             # live calibration (needs a display; TkAgg)
~/miniconda3/bin/python metric.py               # regression metric (line-on-track score)
~/miniconda3/bin/python lenscal.py              # lens-cal self-test
```

## Env
- miniconda 3.13: libxrk, pandas, scipy, Pillow, matplotlib.  system py3.9: pyosmogps (protobuf hangs under miniconda).
- ffmpeg needs the agent Bash sandbox disabled. Freshly-installed native libs may stall on first import (retry/warm up).
