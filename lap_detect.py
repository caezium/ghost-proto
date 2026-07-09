"""Detect laps from GPS alone (ignore corrupt MyChron lap markers).
Start/finish gate = point of global max speed (always on the main straight, crossed every lap).
A lap = each forward crossing of the plane through that point perpendicular to travel.
"""
import numpy as np
from telemetry import load_xrk, clean_gps, to_enu

def detect_laps(parquet, origin=None, corridor=25.0, min_lap=30.0, vmin=5.0):
    g=clean_gps(load_xrk(parquet))
    g=to_enu(g, *origin) if origin else to_enu(g)
    t=g['t'].to_numpy(); E=g['E'].to_numpy(); N=g['N'].to_numpy(); sp=g['speed'].to_numpy()
    # smooth lightly
    k=np.ones(9)/9; E=np.convolve(E,k,'same'); N=np.convolve(N,k,'same')
    # gate = global max-speed point; travel dir = local velocity there
    gi=int(np.argmax(sp)); G=np.array([E[gi],N[gi]])
    u=np.array([E[min(gi+3,len(E)-1)]-E[max(gi-3,0)], N[min(gi+3,len(N)-1)]-N[max(gi-3,0)]])
    u=u/ (np.linalg.norm(u)+1e-9)
    nrm=np.array([-u[1],u[0]])
    P=np.stack([E,N],1)-G
    along=P@u; lat=P@nrm
    cross=[]; last=-1e9
    for i in range(1,len(t)):
        if along[i-1]<0<=along[i] and abs(lat[i])<corridor and sp[i]>vmin and t[i]-last>min_lap:
            # linear-interp crossing time
            frac=-along[i-1]/(along[i]-along[i-1]+1e-9); tc=t[i-1]+frac*(t[i]-t[i-1])
            cross.append(tc); last=tc
    laps=[(a,b,b-a) for a,b in zip(cross[:-1],cross[1:])]
    return g, laps, (G,u)

if __name__=='__main__':
    import sys, glob, os
    origin=None
    # common origin from 0665
    g0=clean_gps(load_xrk('data/xrk_0665.parquet'))
    origin=(g0['lat'].median(),g0['lon'].median(),g0['alt'].median())
    files=sorted(glob.glob('data/session/xrk_*.parquet'))
    allrows=[]
    for f in files:
        tag=os.path.basename(f).replace('xrk_','').replace('.parquet','')
        try:
            _,laps,_=detect_laps(f,origin)
        except Exception as ex:
            print(tag,'ERR',ex); continue
        clean=[d for _,_,d in laps if 40<d<80]
        best=min(clean) if clean else None
        print(f"{tag}: {len(laps)} laps detected; clean(40-80s)={len(clean)}; times="+", ".join(f"{d:.1f}" for _,_,d in laps if 40<d<80))
        for a,b,d in laps:
            if 40<d<80: allrows.append((tag,a,b,d))
    allrows.sort(key=lambda r:r[3])
    print("\nTOP 5 fastest clean laps (GPS-detected):")
    for tag,a,b,d in allrows[:5]: print(f"   {tag}: {d:.2f}s  (xrk {a:.1f}-{b:.1f}s)")
