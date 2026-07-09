"""Camera model for the ghost overlay (pinhole + fisheye).
World = ENU metres. Camera rigidly on the kart: pose = GPS pose + fixed mount offset.

The DJI Action 4 "Wide" lens is a strong fisheye, so straight world lines bow in the
raw footage. To draw overlays ONTO the raw (un-dewarped) footage we must apply the same
lens mapping the camera applied: world -> camera coords -> fisheye distortion -> pixel.

Fisheye model (OpenCV-style equidistant + even polynomial):
    a=xc/zc, b=yc/zc ; r=hypot(a,b) ; th=atan(r)
    th_d = th*(1 + k1*th^2 + k2*th^4)
    u = f*(th_d/r)*a + cx ;  v = f*(th_d/r)*b + cy
With k1=k2=0 this is pure equidistant (r_img = f*th), already far closer to an action cam
than the pinhole (r_img = f*tan th) which over-pushes wide/far points outward.
"""
import numpy as np

class CamModel:
    def __init__(self, W=960, H=540, hfov_deg=120.0, model='fisheye', k1=0.0, k2=0.0,
                 f=None, cx=None, cy=None):
        """Camera intrinsics.

        If `f` (and optionally cx,cy) are given they OVERRIDE the hfov-derived
        focal — use these once you have a real lens calibration (lenscal.py).
        Otherwise `f` is derived from `hfov_deg` (the historical focal proxy) and
        the principal point defaults to the image centre.
        """
        self.W=W; self.H=H
        self.cx=W/2.0 if cx is None else float(cx)
        self.cy=H/2.0 if cy is None else float(cy)
        self.model=model; self.k1=k1; self.k2=k2
        if f is not None:
            self.f=float(f); self.hfov_deg=self._hfov_from_f(self.f)
        else:
            self.set_hfov(hfov_deg)
    def _hfov_from_f(self, f):
        half = (self.W/2.0)/f
        if self.model=='fisheye':
            return float(np.degrees(2.0*half))        # equidistant inverse
        return float(np.degrees(2.0*np.arctan(half)))  # pinhole inverse
    def set_hfov(self, hfov_deg):
        half=np.radians(hfov_deg)/2.0
        # focal so that a ray at +HFOV/2 lands at the image edge, per model
        if self.model=='fisheye':
            self.f=(self.W/2.0)/half              # equidistant: x_edge = f*theta
        else:
            self.f=(self.W/2.0)/np.tan(half)      # pinhole
        self.hfov_deg=hfov_deg

def basis_from(heading, pitch, roll=0.0, yaw=0.0):
    """(right,down,forward) world unit vectors (ENU) for a camera looking along
    heading+yaw (rad, 0=East CCW), pitched DOWN by `pitch`, rolled by `roll`.
    `yaw` is the mount yaw offset (camera optical axis vs kart forward)."""
    h=heading+yaw
    cps,sps=np.cos(h),np.sin(h); cth,sth=np.cos(pitch),np.sin(pitch)
    fwd=np.array([cps*cth, sps*cth, -sth])
    worldup=np.array([0.0,0.0,1.0])
    right=np.cross(fwd,worldup); right/=np.linalg.norm(right)
    down =np.cross(fwd,right);  down/=np.linalg.norm(down)
    if roll:
        cr,sr=np.cos(roll),np.sin(roll)
        right,down = cr*right+sr*down, -sr*right+cr*down
    return right,down,fwd

def project(cam, cam_pos, right, down, fwd, P):
    """Project Nx3 world points P -> (uv Nx2, valid_mask, depth) using cam.model."""
    rel=np.atleast_2d(P)-cam_pos[None,:]
    zc=rel@fwd; xc=rel@right; yc=rel@down
    valid=zc>0.2
    zsafe=np.where(valid,zc,1.0)
    a=xc/zsafe; b=yc/zsafe
    if cam.model=='fisheye':
        r=np.hypot(a,b); r=np.where(r<1e-9,1e-9,r)
        th=np.arctan(r)
        th_d=th*(1.0+cam.k1*th**2+cam.k2*th**4)
        scale=th_d/r
        u=cam.cx+cam.f*scale*a; v=cam.cy+cam.f*scale*b
        valid=valid&(th<np.radians(95.0))   # cull points beyond ~lens limit
    else:
        u=cam.cx+cam.f*a; v=cam.cy+cam.f*b
    return np.stack([u,v],1), valid, zc

def mount_camera_pos(gps_pos, heading, fwd_off=0.10, left_off=0.0, up_off=0.60):
    cps,sps=np.cos(heading),np.sin(heading)
    fwd_h=np.array([cps,sps,0.0]); left=np.array([-sps,cps,0.0]); up=np.array([0,0,1.0])
    return gps_pos+fwd_off*fwd_h+left_off*left+up_off*up

if __name__=='__main__':
    for m in ('pinhole','fisheye'):
        cam=CamModel(model=m); r,d,f=basis_from(0.0,0.0)
        uv,val,z=project(cam,np.zeros(3),r,d,f,np.array([[10.,0,0]]))
        uv2,_,_=project(cam,np.zeros(3),r,d,f,np.array([[10.,8,0]]))  # wide angle point
        print(f"{m:8s} f={cam.f:6.1f}  ctr={uv[0].round(1)} (exp 480,270)  wide(10,8)={uv2[0].round(1)}")
    # fisheye should place the wide point LESS far out than pinhole (barrel)
