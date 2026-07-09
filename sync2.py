"""Sync a DJI clip to an XRK file via accel xcorr. Args: dji_imu_csv xrk_parquet [lo hi]."""
import sys, numpy as np, pandas as pd
from telemetry import load_xrk, clean_gps
d=pd.read_csv(sys.argv[1]); xrk=sys.argv[2]
lo,hi=(float(sys.argv[3]),float(sys.argv[4])) if len(sys.argv)>4 else (0,120)
tv=d['t'].to_numpy(); lin=np.sqrt(d['gx']**2+d['gy']**2+d['gz']**2).to_numpy()
g=clean_gps(load_xrk(xrk)); tx=g['t'].to_numpy(); sp=g['speed'].to_numpy()
o=np.argsort(tx); tx,sp=tx[o],sp[o]; ax=np.abs(np.gradient(sp,tx))
def env(t,x,fs=20.):
    gr=np.arange(t.min(),t.max(),1/fs); xs=np.interp(gr,t,x)
    k=int(fs*0.5); xs=np.convolve(np.abs(xs),np.ones(k)/k,'same')
    return gr,(xs-xs.mean())/(xs.std()+1e-9)
gv,sv=env(tv,lin); gx,sx=env(tx,ax)
res=[]
for off in np.arange(lo,hi,0.1):
    sh=np.interp(gv-off,gx,sx,left=0,right=0); res.append((off,np.dot(sv,sh)/len(sv)))
res.sort(key=lambda r:-r[1])
print("best offset (video_t=xrk_t+off):", round(res[0][0],2), "corr", round(res[0][1],3))
print("top5:", [(round(o,1),round(c,3)) for o,c in res[:5]])
