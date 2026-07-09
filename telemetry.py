"""Ghost-overlay prototype — telemetry layer.
Loads cleaned XRK GPS+IMU, builds a local ENU metric frame, detects laps.
"""
import numpy as np, pandas as pd

R_EARTH = 6378137.0

def load_xrk(parquet_path):
    df = pd.read_parquet(parquet_path)
    g = pd.DataFrame()
    g['t'] = df['timecodes'].to_numpy() / 1000.0  # seconds
    for src,dst in [('GPS Latitude','lat'),('GPS Longitude','lon'),('GPS Altitude','alt'),
                    ('GPS Speed','speed'),('GPS_Yaw_Rate','yawrate'),
                    ('GPS_InlineAcc','ax'),('GPS_LateralAcc','ay'),
                    ('GPS_Satellites','sats'),('GPS_pDOP','pdop'),
                    ('GPS_Position_Accuracy','pacc'),('GPS_Fix','fix'),('RPM','rpm')]:
        g[dst] = pd.to_numeric(df[src], errors='coerce').to_numpy() if src in df else np.nan
    return g

def clean_gps(g, pacc_max=15.0, pdop_max=6.0):
    """Mask implausible fixes, then interpolate position over the masked gaps."""
    g = g.copy()
    # Geo-fence covers the Guangdong tracks used here: GCIC ~23.53N/113.62E and
    # Shajing/XTreme ~22.71N/113.86E. Widened from the old GCIC-only 23-24N box so
    # Shajing fixes are not all masked invalid (GCIC behaviour unchanged).
    bad = (g['pacc']>pacc_max) | (g['pdop']>pdop_max) | (g['fix']<2) | \
          (g['lat']<22.0) | (g['lat']>24.0) | (g['lon']<113.0) | (g['lon']>115.0) | \
          (g['speed']<0) | (g['speed']>60) | (g['alt']<-50) | (g['alt']>1000)
    g['valid'] = ~bad
    for c in ['lat','lon','alt']:
        s = g[c].where(g['valid'])
        g[c] = s.interpolate(limit_direction='both').to_numpy()
    # speed: clip then keep
    g['speed'] = g['speed'].clip(0,60)
    return g

def to_enu(g, lat0=None, lon0=None, alt0=None):
    lat0 = g['lat'].median() if lat0 is None else lat0
    lon0 = g['lon'].median() if lon0 is None else lon0
    alt0 = g['alt'].median() if alt0 is None else alt0
    lat = np.radians(g['lat'].to_numpy()); lon = np.radians(g['lon'].to_numpy())
    l0 = np.radians(lat0); o0 = np.radians(lon0)
    e = (lon - o0) * np.cos(l0) * R_EARTH
    n = (lat - l0) * R_EARTH
    u = g['alt'].to_numpy() - alt0
    g = g.copy(); g['E']=e; g['N']=n; g['U']=u
    g.attrs['origin'] = (lat0,lon0,alt0)
    return g

def heading_from_track(g, smooth=5):
    """Heading (rad, ENU: 0=East, CCW) from velocity direction in EN plane."""
    e = g['E'].to_numpy(); n = g['N'].to_numpy()
    de = np.gradient(e); dn = np.gradient(n)
    # smooth
    k = np.ones(smooth)/smooth
    de = np.convolve(de,k,'same'); dn = np.convolve(dn,k,'same')
    return np.arctan2(dn, de)

if __name__=='__main__':
    import sys
    g = load_xrk(sys.argv[1] if len(sys.argv)>1 else 'data/xrk_0665.parquet')
    print(f"loaded {len(g)} rows, {g['t'].max()-g['t'].min():.1f}s")
    gc = clean_gps(g)
    print(f"valid fixes: {gc['valid'].sum()}/{len(gc)} ({100*gc['valid'].mean():.1f}%)")
    ge = to_enu(gc)
    print(f"origin lat/lon/alt = {ge.attrs['origin']}")
    print(f"ENU extent: E {ge['E'].min():.1f}..{ge['E'].max():.1f}m  N {ge['N'].min():.1f}..{ge['N'].max():.1f}m  U {ge['U'].min():.1f}..{ge['U'].max():.1f}m")
    print(f"track bbox ~ {ge['E'].max()-ge['E'].min():.0f}m x {ge['N'].max()-ge['N'].min():.0f}m")
