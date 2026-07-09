"""Shared calibration params for the align UI and the batch renderer.
Edit live in align_ui.py (SAVE writes params.json); ghost_render.py reads it."""
import json, os
DEFAULTS=dict(
    xrk='data/session/xrk_0659.parquet',  # hero telemetry (healthy)
    dji='/Users/henry/Desktop/DJI_001/DJI_20260527172638_0010_D.MP4',  # hero onboard (RockSteady)
    ghost_xrk='data/session/xrk_0659.parquet', ghost_t0=505.4, ghost_t1=560.1,  # ghost = fastest-lap window
    offset=34.7,         # sync: video_t = xrk_t + offset (s)
    win_start=262.5, win_dur=55.6, fps=10.0,  # hero-lap video window
    hero_lap_start=227.8,
    model='fisheye',     # 'fisheye' | 'pinhole'
    hfov=115.0,          # horizontal FOV (deg) -> focal length
    k1=0.0, k2=0.0,      # fisheye distortion polynomial
    pitch=-8.0,          # camera down-pitch (deg; negative = horizon lower in frame)
    roll=0.0,            # camera roll (deg)
    yaw=-5.0,            # mount yaw offset: optical axis vs kart forward (deg)
    cam_h=0.95,          # camera height above the line plane (m)
    fwd=0.10, left=0.35, # mount fwd / left offset (m) — left+ = radiator (left) mount
    look=22.0,           # racing-line lookahead (m)
    gap=0.5,             # fallback ghost time gap (s) when no real ghost lap
    ghost_mode='chase',  # 'chase' (lead ahead on fast line) | 'distance' (same track pos)
    ghost_lead_m=14.0,   # chase: metres ahead on the fast line
    W=960, H=540,
)
PATH='params.json'
def load(path=PATH):
    p=dict(DEFAULTS)
    if os.path.exists(path): p.update(json.load(open(path)))
    return p
def save(p, path=PATH):
    json.dump({k:p[k] for k in p}, open(path,'w'), indent=2)
if __name__=='__main__':
    save(load()); print('wrote', PATH)
