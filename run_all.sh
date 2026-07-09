#!/bin/bash
# End-to-end ghost-overlay prototype (healthy re-pairing). Run from ghost-proto/.
# Hero onboard = DJI 0010 (RockSteady), telemetry = XRK 0659 (100% GPS). Ghost = 0659 fastest lap.
# Requires: ~/miniconda3/bin/python (libxrk,pandas,pyarrow,scipy,Pillow,matplotlib);
#           system py3.9 with pyosmogps; ffmpeg.
set -e
PY=~/miniconda3/bin/python
PY39=/Applications/Xcode.app/Contents/Developer/usr/bin/python3
DJI="$HOME/Desktop/DJI_001/DJI_20260527172638_0010_D.MP4"     # RockSteady on-track onboard
WIN_START=262.5; WIN_DUR=55.6                                  # hero lap window in video (offset 34.7)
mkdir -p data data/session frames out
echo "[1/7] extract all session XRK -> parquet";  $PY extract_session.py
echo "[2/7] detect laps from GPS (lap markers corrupt -> ignore)"; $PY lap_detect.py | tail -8
echo "[3/7] DJI 0010 IMU -> csv (for sync)";       $PY39 dji_imu_csv.py "$DJI" data/dji_imu_0010.csv
echo "[4/7] sync DJI 0010 <-> XRK 0659";           $PY sync2.py data/dji_imu_0010.csv data/session/xrk_0659.parquet -30 60
echo "[5/7] build ghost = 0659 fastest lap (505.4-560.1s)"; $PY build_ghost.py data/session/xrk_0659.parquet 505.4 560.1
echo "[6/7] extract hero frames + render";  \
  ffmpeg -hide_banner -loglevel error -ss $WIN_START -i "$DJI" -t $WIN_DUR -vf "fps=10,scale=960:540" -q:v 3 frames/f_%04d.jpg -y; \
  $PY ghost_render.py --out out/ghost_full --ghost_path data/ghost_lap.npz
echo "[7/7] encode mp4 (+audio)";  \
  ffmpeg -hide_banner -loglevel error -framerate 10 -i out/ghost_full/f_%04d.jpg -ss $WIN_START -t $WIN_DUR -i "$DJI" \
    -map 0:v -map 1:a -c:v libx264 -pix_fmt yuv420p -crf 20 -c:a aac -shortest out/ghost_overlay.mp4 -y
echo "DONE -> out/ghost_overlay.mp4   (tune live: $PY align_ui.py)"
# NOTE: hero telemetry + calibration live in params.json (xrk=data/session/xrk_0659.parquet, offset 34.7,
#       win_start 262.5, fisheye hfov115 pitch-8 yaw-5 cam_h0.95). ghost_render --xrk only overrides if passed.
