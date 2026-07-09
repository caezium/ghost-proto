"""Final ghost-overlay render: real onboard frames + 3D translucent ghost kart + racing line.
Uses fisheye lens model + full mount calibration from params.json.

Ghost source (priority):
  ghost_path data/ghost_lap.npz  -> a real second lap (t,E,N,hd) -> distance-synced to hero
  else: hero's own line `gap` s ahead ("chase your faster self").
"""
import numpy as np, glob, os, argparse
from PIL import Image, ImageDraw
from render import build_interp, at
import camera as cammod
import params as P

# kart box in kart frame (m): x=forward, y=left, z=up
L,Wd,Ht=1.9,1.1,0.55
BOX=np.array([[ L/2, Wd/2,0],[ L/2,-Wd/2,0],[-L/2,-Wd/2,0],[-L/2,Wd/2,0],
              [ L/2, Wd/2,Ht],[ L/2,-Wd/2,Ht],[-L/2,-Wd/2,Ht],[-L/2,Wd/2,Ht]])
FACES=[(0,1,2,3),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
FCOL=[(0,0,0,0),(0,255,90,150),(40,255,120,140),(0,235,80,165),(40,255,120,140),(0,235,80,165)]
EDGE=(180,255,200,255)  # bright outline so the ghost is unmistakable

def kart_to_world(pos,heading,pts):
    c,s=np.cos(heading),np.sin(heading)
    Rk=np.array([[c,-s,0],[s,c,0],[0,0,1]])
    return (Rk@pts.T).T+pos

def _clip(uv,W,H,m=4000):
    return [(float(np.clip(u,-m,W+m)),float(np.clip(v,-m,H+m))) for u,v in uv]

def draw_ghost(dr,cam,cam_pos,basis,gpos,ghd):
    r,d,f=basis
    # require the kart CENTRE to be in front of the camera (robust to edge corners)
    cuv,cval,_=cammod.project(cam,cam_pos,r,d,f,gpos[None,:])
    if not cval[0]: return False
    W=kart_to_world(gpos,ghd,BOX)
    uv,val,z=cammod.project(cam,cam_pos,r,d,f,W)
    # robustness: every corner must be safely in front; reject near-camera/degenerate boxes
    if not (z>1.0).all(): return False
    # a 1.9 m box at >5 m must be compact on screen; if corners sprawl, it's a projection artifact
    if uv[:,0].max()-uv[:,0].min() > cam.W*0.6 or uv[:,1].max()-uv[:,1].min() > cam.H*0.6:
        return False
    sh=kart_to_world(gpos,ghd,np.array([[L/2,Wd/2+.15,0],[L/2,-Wd/2-.15,0],[-L/2,-Wd/2-.15,0],[-L/2,Wd/2+.15,0]]))
    suv,sval,sz=cammod.project(cam,cam_pos,r,d,f,sh)
    if (sz>1.0).all(): dr.polygon([tuple(q) for q in suv],fill=(0,0,0,80))
    for i in sorted(range(len(FACES)),key=lambda i:-np.mean([z[k] for k in FACES[i]])):
        dr.polygon([tuple(uv[k]) for k in FACES[i]],fill=FCOL[i],outline=EDGE,width=2)
    return True

def make_cam(p):
    # explicit f/cx/cy (from a real lens cal) override the hfov focal proxy when present
    return cammod.CamModel(W=int(p['W']),H=int(p['H']),hfov_deg=p['hfov'],model=p['model'],
                           k1=p['k1'],k2=p['k2'],
                           f=p.get('f'),cx=p.get('cx'),cy=p.get('cy'))

def pose(I,p,t_x):
    E0,N0,hd,sp=at(I,t_x)
    cam_pos=cammod.mount_camera_pos(np.array([E0,N0,0.]),hd,fwd_off=p['fwd'],left_off=p['left'],up_off=p['cam_h'])
    basis=cammod.basis_from(hd,np.radians(p['pitch']),np.radians(p['roll']),np.radians(p['yaw']))
    return E0,N0,hd,sp,cam_pos,basis

def render(p, frames_dir, out, indices=None, ghost_path=None):
    I=build_interp(p['xrk']); cam=make_cam(p)
    t=I['t']; E=I['E']; N=I['N']
    s=np.concatenate([[0],np.cumsum(np.hypot(np.diff(E),np.diff(N)))])
    gh=None
    if ghost_path and os.path.exists(ghost_path):
        d=np.load(ghost_path)
        gs=np.concatenate([[0],np.cumsum(np.hypot(np.diff(d['E']),np.diff(d['N'])))])
        gh=dict(t=d['t'],E=d['E'],N=d['N'],hd=d['hd'],s=gs,lt=float(d['laptime']))
    frames=sorted(glob.glob(os.path.join(frames_dir,'f_*.jpg')))
    if indices: frames=[frames[i] for i in indices]
    os.makedirs(out,exist_ok=True); nd=0
    for fp in frames:
        gi=int(os.path.basename(fp)[2:6])-1
        t_v=p['win_start']+gi/p['fps']; t_x=t_v-p['offset']
        im=Image.open(fp).convert('RGB'); dr=ImageDraw.Draw(im,'RGBA')
        if I['t'].min()<=t_x<=I['t'].max():
            E0,N0,hd,sp,cam_pos,basis=pose(I,p,t_x); r,d,f=basis
            tt=t_x+np.arange(0.05,8,0.05); Ee=np.interp(tt,t,E); Nn=np.interp(tt,t,N)
            ss=np.cumsum(np.hypot(np.diff(Ee,prepend=E0),np.diff(Nn,prepend=N0)))
            keep=ss<=p['look']; Ph=np.stack([Ee[keep],Nn[keep],np.zeros(keep.sum())],1)
            uv,val,_=cammod.project(cam,cam_pos,r,d,f,Ph)
            pts=[tuple(q) for q,ok in zip(uv,val) if ok and -60<=q[1]<p['H']+60]
            if len(pts)>1: dr.line(pts,fill=(0,210,255,180),width=3)
            s_now=np.interp(t_x,t,s)
            if gh is not None:
                # SPATIAL distance-sync: anchor = nearest point on ghost line to hero pos,
                # then step `lead` metres ahead along the ghost line (robust to lap-length/GPS diffs).
                j=int(np.argmin((gh['E']-E0)**2+(gh['N']-N0)**2))
                lead=p['ghost_lead_m'] if p['ghost_mode']=='chase' else 0.0
                sg=min(gh['s'][j]+lead,gh['s'][-1])
                tg=np.interp(sg,gh['s'],gh['t'])
                gpos=np.array([np.interp(tg,gh['t'],gh['E']),np.interp(tg,gh['t'],gh['N']),0.])
                gH=np.interp(tg,gh['t'],gh['hd'])
                label=f"GHOST: fastest lap {gh['lt']:.2f}s  (+{lead:.0f}m ahead on fast line)"
                # draw the ghost's upcoming fast line (magenta), in CONTIGUOUS on-screen runs only
                gtt=tg+np.arange(0.0,6.0,0.04)
                gEE=np.interp(gtt,gh['t'],gh['E']); gNN=np.interp(gtt,gh['t'],gh['N'])
                gss=np.cumsum(np.hypot(np.diff(gEE,prepend=gpos[0]),np.diff(gNN,prepend=gpos[1])))
                gk=gss<=min(p['look'],16.0); Pg=np.stack([gEE[gk],gNN[gk],np.zeros(gk.sum())],1)
                guv,gval,_=cammod.project(cam,cam_pos,r,d,f,Pg)
                run=[]
                for q,ok in zip(guv,gval):
                    onscreen=ok and -30<=q[0]<p['W']+30 and -30<=q[1]<p['H']+30
                    if onscreen: run.append((float(q[0]),float(q[1])))
                    else:
                        if len(run)>1: dr.line(run,fill=(255,0,200,170),width=3)
                        run=[]
                if len(run)>1: dr.line(run,fill=(255,0,200,170),width=3)
            else:
                s_ghost=s_now+p['gap']*max(sp,4); tg=np.interp(s_ghost,s,t)
                gpos=np.array([np.interp(tg,t,E),np.interp(tg,t,N),0.]); gH=np.interp(tg,t,I['hd'])
                label=f"GHOST +{p['gap']:.1f}s"
            if draw_ghost(dr,cam,cam_pos,basis,gpos,gH): nd+=1
            dr.text((10,10),f"{label}  t_v={t_v:.1f}s v={sp*3.6:.0f}km/h [{p['model']} hfov{p['hfov']:.0f} yaw{p['yaw']:.0f} camh{p['cam_h']:.1f}]",fill=(255,255,0,255))
            dr.text((10,p['H']-22),"prototype: AiM XRK GPS+IMU -> 3D ghost on DJI onboard",fill=(255,255,255,200))
        im.save(os.path.join(out,os.path.basename(fp)))
    print(f"rendered {len(frames)} frames, ghost in {nd} -> {out}")

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--frames',default='frames'); ap.add_argument('--out',default='out/ghost')
    ap.add_argument('--xrk',default=None, help='override hero telemetry (default: params.json)')
    ap.add_argument('--ghost_path',default=''); ap.add_argument('--indices',default='')
    ap.add_argument('--set',action='append',default=[],help='override param, e.g. --set yaw=-10')
    a=ap.parse_args()
    p=P.load()
    if a.xrk: p['xrk']=a.xrk   # only override hero telemetry if explicitly passed
    for kv in a.set:
        k,v=kv.split('=')
        p[k]=type(P.DEFAULTS[k])(v) if k in P.DEFAULTS else v
    idx=[int(x) for x in a.indices.split(',')] if a.indices else None
    render(p,a.frames,a.out,idx,a.ghost_path or None)
