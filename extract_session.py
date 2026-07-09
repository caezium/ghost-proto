import glob, os, sys
from libxrk import aim_xrk
import pyarrow.parquet as pq
src=os.path.expanduser('~/Desktop/XRK/GCIC_05_2728')
os.makedirs('data/session',exist_ok=True)
for f in sorted(glob.glob(os.path.join(src,'*.xrk'))):
    tag=os.path.basename(f).split('_')[-1].replace('.xrk','')  # 0655 etc
    out=f'data/session/xrk_{tag}.parquet'
    if os.path.exists(out): print('skip',tag); continue
    try:
        log=aim_xrk(f); tbl=log.get_channels_as_table(); pq.write_table(tbl,out)
        print(f'{tag}: rows={tbl.num_rows}')
    except Exception as e:
        print(f'{tag}: ERR {e}')
