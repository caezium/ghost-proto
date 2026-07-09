"""Ghost-overlay renderer (throwaway prototype).
Projects GPS racing line(s) into onboard frames using a kart-rigid pinhole camera.
"""
import numpy as np, pandas as pd, glob, os, argparse
from PIL import Image, ImageDraw
from telemetry import load_xrk, clean_gps, to_enu, heading_from_track
import camera as cammod

def build_interp(parquet, register=False, centerline=None, fuse=False):
    """Hero trajectory interpolant in the file's own ENU frame.

    register=True snaps the whole trajectory PER-CORNER laterally onto the
    session-averaged centerline (registration.session_centerline), removing
    corner-dependent GPS bias. `centerline` (cE,cN) can be passed to avoid
    rebuilding it. Off-track points (pit/in-laps) are bounded by the snap's
    max_shift clamp, so this is safe to apply to a whole file.

    fuse=True replaces the moving-average smoother with the GPS+IMU EKF
    (fusion.fuse_trajectory). OFF by default: on this 100 Hz / 100%-GPS XRK the
    EKF is NOT measurably better than the moving average (see fusion.py findings),
    so it is opt-in for sparse-GPS / dropout-prone sessions only.
    """
    g = to_enu(clean_gps(load_xrk(parquet)))
    t = g['t'].to_numpy()
    # smooth E/N a touch (GPS noise) with a short moving average
    def sm(x,k=9):
        ker=np.ones(k)/k; return np.convolve(x,ker,'same')
    if fuse:
        try:
            from fusion import fuse_trajectory
            fr=fuse_trajectory(parquet, origin=g.attrs['origin'])
            return dict(t=fr['t'],E=fr['E'],N=fr['N'],hd=np.unwrap(fr['hd']),
                        sp=fr['sp'],origin=g.attrs['origin'])
        except Exception as e:
            print(f"[build_interp] fusion skipped, using moving-average: {e}")
    E=sm(g['E'].to_numpy()); N=sm(g['N'].to_numpy())
    if register:
        try:
            from registration import session_centerline, snap_to_centerline
            if centerline is None:
                cE,cN,_=session_centerline(parquet)
            else:
                cE,cN=centerline
            E,N,_=snap_to_centerline(E,N,cE,cN)
            E=sm(E); N=sm(N)
        except Exception as e:
            print(f"[build_interp] registration skipped: {e}")
    hd = heading_from_track(g.assign(E=E,N=N), smooth=11)
    # unwrap heading for safe interpolation
    hdu = np.unwrap(hd)
    sp = g['speed'].to_numpy()
    return dict(t=t,E=E,N=N,hd=hdu,sp=sp,origin=g.attrs['origin'])

def at(I, tq):
    return (np.interp(tq,I['t'],I['E']), np.interp(tq,I['t'],I['N']),
            np.interp(tq,I['t'],I['hd']), np.interp(tq,I['t'],I['sp']))

def render(args):
    I = build_interp(args.xrk)
    cam = cammod.CamModel(W=args.W,H=args.H,hfov_deg=args.hfov)
    frames = sorted(glob.glob(os.path.join(args.frames,'f_*.jpg')))
    if args.indices:
        idxs=[int(x) for x in args.indices.split(',')]
        frames=[frames[i] for i in idxs]
    os.makedirs(args.out,exist_ok=True)
    fps=args.fps
    for fi,fp in enumerate(frames):
        gi = (int(os.path.basename(fp)[2:6]) - 1)  # f_0001 -> 0
        t_v = args.win_start + gi/fps
        t_x = t_v - args.offset
        if t_x < I['t'].min() or t_x > I['t'].max(): 
            Image.open(fp).save(os.path.join(args.out,os.path.basename(fp))); continue
        E0,N0,hd,sp = at(I,t_x)
        gps_pos=np.array([E0,N0,0.0])
        cam_pos = cammod.mount_camera_pos(gps_pos, hd, up_off=args.cam_h, fwd_off=args.fwd)
        r,d,f = cammod.basis_from(hd, np.radians(args.pitch), np.radians(args.roll))
        # --- hero own line ahead (self test): sample forward by ARC DISTANCE up to `look` metres ---
        tt = t_x + np.arange(0.05, 8.0, 0.05)
        Ee=np.interp(tt,I['t'],I['E']); Nn=np.interp(tt,I['t'],I['N'])
        seg=np.hypot(np.diff(Ee,prepend=E0),np.diff(Nn,prepend=N0)); s=np.cumsum(seg)
        keep = s<=args.look
        Eh=Ee[keep]; Nh=Nn[keep]
        Ph=np.stack([Eh,Nh,np.zeros_like(Eh)],1)
        uvh,valh,zh = cammod.project(cam,cam_pos,r,d,f,Ph)
        im=Image.open(fp).convert('RGB'); dr=ImageDraw.Draw(im,'RGBA')
        pts=[(float(u),float(v)) for (u,v),ok in zip(uvh,valh) if ok and 0<=u<args.W and -50<=v<args.H+50]
        if len(pts)>1:
            dr.line(pts,fill=(0,200,255,200),width=4)
            for (u,v) in pts[::6]:
                dr.ellipse([u-3,v-3,u+3,v+3],fill=(0,200,255,180))
        # HUD
        dr.text((10,10),f"t_v={t_v:.2f}s t_x={t_x:.2f}s off={args.offset} hfov={args.hfov} pitch={args.pitch} camh={args.cam_h} v={sp:.1f}m/s",fill=(255,255,0,255))
        im.save(os.path.join(args.out,os.path.basename(fp)))
    print(f"rendered {len(frames)} -> {args.out}")

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--xrk',default='data/xrk_0665.parquet')
    ap.add_argument('--frames',default='frames')
    ap.add_argument('--out',default='out/test')
    ap.add_argument('--win_start',type=float,default=45.0)
    ap.add_argument('--offset',type=float,default=40.0)
    ap.add_argument('--fps',type=float,default=10.0)
    ap.add_argument('--hfov',type=float,default=120.0)
    ap.add_argument('--pitch',type=float,default=10.0)
    ap.add_argument('--roll',type=float,default=0.0)
    ap.add_argument('--cam_h',type=float,default=1.0)
    ap.add_argument('--fwd',type=float,default=0.1)
    ap.add_argument('--look',type=float,default=3.5)
    ap.add_argument('--W',type=int,default=960); ap.add_argument('--H',type=int,default=540)
    ap.add_argument('--indices',default='')
    render(ap.parse_args())
