#!/usr/bin/env python3
"""Minimal control panel for the ghost-overlay prototype.
  ~/miniconda3/bin/python app.py   then open http://localhost:8765

Run/choose pipeline steps, edit config (params.json), live-preview a debug frame,
and play the result video. Stdlib only (http.server) — no extra deps.
"""
import os, json, glob, io, re, subprocess, threading, urllib.parse, mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from functools import lru_cache
import numpy as np
import params as P

DJI_DIR=os.path.expanduser('~/Desktop/DJI_001')
XRK_DIR=os.path.expanduser('~/Desktop/XRK')

CONFIG_DOCS={
 'offset':'TIME SYNC. video_time = xrk_time + offset (s). Auto-set by Analyze. Nudge ±0.1 if the ghost leads/lags the kart.',
 'win_start':'Video time (s) where the hero lap starts in the clip (= hero_lap_start + offset). Set by Apply.',
 'win_dur':'Length of the hero-lap window to render (s). Set by Apply.',
 'fps':'Frames per second to render. 10 = fast preview, 25/50 = smooth final.',
 'hfov':'Camera horizontal field-of-view (deg) → focal length. Bigger = wider. RockSteady ≈115, RockSteady-OFF ≈145. Tune so the line spans the real track width.',
 'k1':'Fisheye distortion term (advanced). Leave 0 unless straight edges still bow.',
 'k2':'Fisheye distortion term 2 (advanced). Leave 0.',
 'pitch':'Camera up/down tilt (deg). NEGATIVE pushes horizon DOWN / line UP. If the ghost floats above the road, make pitch more negative; if it sinks below, less.',
 'roll':'Camera roll (deg). Rotate if the overlay leans relative to the horizon.',
 'yaw':'Camera left/right aim vs kart heading (deg). NEGATIVE aims RIGHT (inward, left-side mount). If the ghost sits left of where the kart points, increase; right, decrease.',
 'cam_h':'Effective camera height above the track (m). HIGHER pushes the line/ghost DOWN onto the road; lower lifts it toward the horizon.',
 'fwd':'Mount forward offset on the kart (m).',
 'left':'Mount left offset (m). left+ = camera on the LEFT (radiator) side.',
 'look':'How far ahead (m) to draw the racing line.',
 'ghost_lead_m':'CHASE mode: how many metres ahead on the fast line the ghost kart sits.',
 'ghost_t0':'Ghost lap start time in its XRK (s). Set by Apply.',
 'ghost_t1':'Ghost lap end time (s). Set by Apply.',
 'model':'Lens model: fisheye (action cams) or pinhole (rectilinear).',
 'ghost_mode':'chase = ghost a fixed distance ahead on the fast line; distance = ghost at YOUR exact track position (pure line comparison).',
}
TUNE_ORDER=['Analyze a pairing (auto sync + laps), pick hero & ghost laps, Apply.',
 '1. offset — fine-tune so the ghost moves WITH the kart (sync).',
 '2. hfov — so the cyan line spans the real track width.',
 '3. yaw — so the ghost sits where the kart is actually pointing.',
 '4. pitch + cam_h — so the line/ghost sit ON the tarmac (not floating or sunk).',
 '5. roll — only if the overlay looks tilted.',
 '6. ghost_lead_m — how far ahead the chase ghost sits.']

_dur={}
def dji_dur(path):
    if path not in _dur:
        try: _dur[path]=float(subprocess.run(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',path],capture_output=True,text=True).stdout.strip())
        except Exception: _dur[path]=0.0
    return _dur[path]

def dt_from_name(name):  # DJI_20260527172638_0010 -> 05/27 17:26
    m=re.search(r'(\d{8})(\d{6})',name)
    return f"{m.group(1)[4:6]}/{m.group(1)[6:8]} {m.group(2)[:2]}:{m.group(2)[2:4]}" if m else ''

def sanitize(p): return re.sub(r'\W+','_',os.path.relpath(p,XRK_DIR)).strip('_')
def parquet_for(xrk): return f"data/session/{sanitize(xrk)}.parquet"

def ensure_parquet(xrk):
    pq=parquet_for(xrk)
    if not os.path.exists(pq):
        from libxrk import aim_xrk
        import pyarrow.parquet as pqw
        os.makedirs('data/session',exist_ok=True)
        pqw.write_table(aim_xrk(xrk).get_channels_as_table(),pq)
    return pq

def ensure_dji_imu(dji):
    csv=f"data/dji_imu_{re.sub(r'[^0-9]','',os.path.basename(dji))[-8:]}.csv"
    if not os.path.exists(csv):
        subprocess.run([PY39,'dji_imu_csv.py',dji,csv],capture_output=True,text=True,cwd=ROOT)
    return csv

def compute_sync(dji_csv,pq,lo=-30,hi=60):
    import pandas as pd
    from telemetry import load_xrk, clean_gps
    d=pd.read_csv(dji_csv); tv=d['t'].to_numpy(); lin=np.sqrt(d['gx']**2+d['gy']**2+d['gz']**2).to_numpy()
    g=clean_gps(load_xrk(pq)); tx=g['t'].to_numpy(); sp=g['speed'].to_numpy()
    o=np.argsort(tx); tx,sp=tx[o],sp[o]; ax=np.abs(np.gradient(sp,tx))
    def env(t,x,fs=20.):
        gr=np.arange(t.min(),t.max(),1/fs); xs=np.interp(gr,t,x)
        k=int(fs*0.5); xs=np.convolve(np.abs(xs),np.ones(k)/k,'same'); return gr,(xs-xs.mean())/(xs.std()+1e-9)
    gv,sv=env(tv,lin); gx,sx=env(tx,ax); best=(lo,-9)
    for off in np.arange(lo,hi,0.1):
        c=float(np.dot(sv,np.interp(gv-off,gx,sx,left=0,right=0))/len(sv))
        if c>best[1]: best=(round(float(off),1),round(c,3))
    return best

def list_sources():
    djis=[{'path':p,'name':os.path.basename(p),'dur':round(dji_dur(p)),'dt':dt_from_name(p)}
          for p in sorted(glob.glob(os.path.join(DJI_DIR,'*.MP4'))) if dji_dur(p)>20]
    xrks=[{'path':p,'name':os.path.basename(p),'folder':os.path.basename(os.path.dirname(p))}
          for p in sorted(glob.glob(os.path.join(XRK_DIR,'*','*.xrk')))]
    return {'djis':djis,'xrks':xrks}

def analyze_pair(dji,xrk):
    pq=ensure_parquet(xrk)
    from lap_detect import detect_laps
    _,laps,_=detect_laps(pq)
    laps=[{'i':i,'t0':round(a,1),'t1':round(b,1),'dur':round(d,2)} for i,(a,b,d) in enumerate(laps) if 30<d<90]
    csv=ensure_dji_imu(dji); off,corr=compute_sync(csv,pq)
    laps_sorted=sorted(laps,key=lambda l:l['dur'])
    fastest=laps_sorted[0]['i'] if laps_sorted else 0
    hero=laps[len(laps)//2]['i'] if laps else 0
    return {'offset':off,'corr':corr,'laps':laps,'fastest':fastest,'hero':hero,'pq':pq}

def apply_pair(dji,xrk,offset,hero,ghost,laps):
    L={l['i']:l for l in laps}; h=L[int(hero)]; g=L[int(ghost)]
    p=P.load()
    p.update(dict(dji=dji,xrk=parquet_for(xrk),ghost_xrk=parquet_for(xrk),
                  offset=float(offset),hero_lap_start=h['t0'],
                  win_start=round(h['t0']+float(offset),2),win_dur=round(h['dur']+1.0,2),
                  ghost_t0=g['t0'],ghost_t1=g['t1']))
    P.save(p)
    log=[]
    r=subprocess.run([PY,'build_ghost.py',parquet_for(xrk),str(g['t0']),str(g['t1'])],capture_output=True,text=True,env=ENV,cwd=ROOT)
    log.append(r.stdout.strip() or r.stderr.strip()[-300:])
    for f in glob.glob('frames/f_*.jpg'): os.remove(f)
    vf=f"fps={p['fps']},scale={p['W']}:{p['H']}"
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-ss',str(p['win_start']),'-i',dji,'-t',str(p['win_dur']),'-vf',vf,'-q:v','3','frames/f_%04d.jpg','-y'],cwd=ROOT)
    log.append(f"hero lap{hero} ({h['dur']}s) | ghost lap{ghost} ({g['dur']}s) | offset {offset} | frames refreshed")
    return '\n'.join(log)

ROOT=os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT)
PY=os.path.expanduser('~/miniconda3/bin/python')
PY39='/Applications/Xcode.app/Contents/Developer/usr/bin/python3'
PORT=8765
ENV=dict(os.environ, PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION='python')

# in-process preview render, with telemetry cached by xrk path
import ghost_render as GR
GR.build_interp=lru_cache(maxsize=4)(GR.build_interp)
_lock=threading.Lock()

def STEPS():
    p=P.load()
    dji=p['dji']; gx=p['ghost_xrk']
    fps=p['fps']; ws=p['win_start']; wd=p['win_dur']
    vf=f"fps={fps},scale={p['W']}:{p['H']}"
    return [
      ('extract',  'Extract session XRK',  [PY,'extract_session.py']),
      ('laps',     'Detect laps (GPS)',    [PY,'lap_detect.py']),
      ('imu',      'DJI IMU (for sync)',   [PY39,'dji_imu_csv.py',dji,'data/dji_imu_0010.csv']),
      ('sync',     'Sync DJI↔XRK',         [PY,'sync2.py','data/dji_imu_0010.csv',p['xrk'],'-30','60']),
      ('ghost',    'Build ghost lap',      [PY,'build_ghost.py',gx,str(p['ghost_t0']),str(p['ghost_t1'])]),
      ('frames',   'Extract hero frames',  ['ffmpeg','-hide_banner','-loglevel','error','-ss',str(ws),'-i',dji,'-t',str(wd),'-vf',vf,'-q:v','3','frames/f_%04d.jpg','-y']),
      ('render',   'Render overlay',       [PY,'ghost_render.py','--out','out/ghost_full','--ghost_path','data/ghost_lap.npz']),
      ('encode',   'Encode video (+audio)',['ffmpeg','-hide_banner','-loglevel','error','-framerate',str(fps),'-i','out/ghost_full/f_%04d.jpg','-ss',str(ws),'-t',str(wd),'-i',dji,'-map','0:v','-map','1:a','-c:v','libx264','-pix_fmt','yuv420p','-crf','20','-c:a','aac','-shortest','out/ghost_overlay.mp4','-y']),
    ]

def run_step(sid):
    steps={s[0]:s for s in STEPS()}
    if sid=='all':
        out=[]
        for s in STEPS():
            r=subprocess.run(s[2],capture_output=True,text=True,env=ENV,cwd=ROOT)
            out.append(f"$ {s[1]}\n{(r.stdout+r.stderr).strip()[-1500:]}\n[exit {r.returncode}]")
            if r.returncode: break
        return '\n\n'.join(out)
    if sid not in steps: return f"unknown step: {sid}"
    s=steps[sid]
    r=subprocess.run(s[2],capture_output=True,text=True,env=ENV,cwd=ROOT)
    txt=(r.stdout+r.stderr)
    # strip libxrk parse noise
    txt='\n'.join(l for l in txt.splitlines() if not any(k in l for k in('Unknown units','invalid value encountered','RuntimeWarning','aim_xrk(')))
    return f"$ {' '.join(os.path.basename(x) for x in s[2][:3])} ...\n{txt.strip()}\n[exit {r.returncode}]"

def preview(frame):
    with _lock:
        p=P.load()
        gp='data/ghost_lap.npz' if os.path.exists('data/ghost_lap.npz') else None
        os.makedirs('out/_preview',exist_ok=True)
        for f in glob.glob('out/_preview/*.jpg'): os.remove(f)
        GR.render(p,'frames','out/_preview',indices=[int(frame)],ghost_path=gp)
        fs=glob.glob('out/_preview/*.jpg')
        return open(fs[0],'rb').read() if fs else b''

class H(BaseHTTPRequestHandler):
    def log_message(self,*a): pass
    def _send(self,code,body, ctype='application/json',extra=None):
        if isinstance(body,str): body=body.encode()
        self.send_response(code); self.send_header('Content-Type',ctype)
        self.send_header('Content-Length',str(len(body)))
        for k,v in (extra or {}).items(): self.send_header(k,v)
        self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        u=urllib.parse.urlparse(self.path); q=urllib.parse.parse_qs(u.query)
        if u.path=='/': return self._send(200,HTML,'text/html')
        if u.path=='/api/state':
            p=P.load(); nf=len(glob.glob('frames/f_*.jpg'))
            return self._send(200,json.dumps({'params':p,'frames':nf,
                'video':os.path.exists('out/ghost_overlay.mp4'),
                'steps':[{'id':s[0],'label':s[1]} for s in STEPS()]}))
        if u.path=='/api/preview':
            try: return self._send(200,preview(q.get('frame',['0'])[0]),'image/jpeg',{'Cache-Control':'no-store'})
            except Exception as e: return self._send(500,str(e),'text/plain')
        if u.path=='/api/sources': return self._send(200,json.dumps(list_sources()))
        if u.path=='/api/docs': return self._send(200,json.dumps({'docs':CONFIG_DOCS,'tune':TUNE_ORDER}))
        if u.path=='/video': return self._video('out/ghost_overlay.mp4')
        return self._send(404,'not found','text/plain')
    def do_POST(self):
        n=int(self.headers.get('Content-Length',0)); body=self.rfile.read(n).decode() if n else '{}'
        u=urllib.parse.urlparse(self.path)
        if u.path=='/api/params':
            p=P.load(); p.update(json.loads(body)); P.save(p); return self._send(200,json.dumps({'ok':True}))
        if u.path=='/api/run':
            sid=json.loads(body).get('step',''); return self._send(200,json.dumps({'output':run_step(sid)}))
        if u.path=='/api/analyze':
            b=json.loads(body)
            try: return self._send(200,json.dumps(analyze_pair(b['dji'],b['xrk'])))
            except Exception as e: return self._send(500,json.dumps({'error':str(e)}))
        if u.path=='/api/apply':
            b=json.loads(body)
            try: return self._send(200,json.dumps({'output':apply_pair(b['dji'],b['xrk'],b['offset'],b['hero'],b['ghost'],b['laps'])}))
            except Exception as e: return self._send(500,json.dumps({'error':str(e)}))
        return self._send(404,'not found','text/plain')
    def _video(self,path):
        if not os.path.exists(path): return self._send(404,'no video','text/plain')
        sz=os.path.getsize(path); rng=self.headers.get('Range')
        start,end=0,sz-1
        if rng and rng.startswith('bytes='):
            a,_,b=rng[6:].partition('-'); start=int(a) if a else 0; end=int(b) if b else sz-1
        end=min(end,sz-1); length=end-start+1
        self.send_response(206 if rng else 200)
        self.send_header('Content-Type','video/mp4'); self.send_header('Accept-Ranges','bytes')
        if rng: self.send_header('Content-Range',f'bytes {start}-{end}/{sz}')
        self.send_header('Content-Length',str(length)); self.end_headers()
        with open(path,'rb') as f:
            f.seek(start); rem=length
            while rem>0:
                chunk=f.read(min(65536,rem));
                if not chunk: break
                self.wfile.write(chunk); rem-=len(chunk)

HTML=r"""<!doctype html><html><head><meta charset=utf8><title>Ghost Overlay</title>
<style>
:root{color-scheme:dark}
*{box-sizing:border-box}body{margin:0;font:13px/1.4 -apple-system,system-ui,sans-serif;background:#11141a;color:#dce3ee}
h1{font-size:15px;margin:0;padding:10px 14px;background:#0b0e13;border-bottom:1px solid #232a36;font-weight:600}
h2{font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:#7c8aa0;margin:0 0 8px}
.wrap{display:grid;grid-template-columns:230px 300px 1fr;gap:12px;padding:12px}
.card{background:#171b22;border:1px solid #232a36;border-radius:8px;padding:12px}
button{font:inherit;background:#222b3a;color:#dce3ee;border:1px solid #2f3a4d;border-radius:6px;padding:6px 9px;cursor:pointer;width:100%;text-align:left;margin-bottom:5px}
button:hover{background:#2c374a}button:active{transform:translateY(1px)}
button.go{background:#1d6f4a;border-color:#2a8f63;text-align:center;font-weight:600}
button.run{background:#274060;border-color:#356;text-align:center;font-weight:600}
.row{display:flex;justify-content:space-between;align-items:center;gap:6px;margin:3px 0}
.row label{color:#9fb0c8;flex:1}
input,select{font:inherit;background:#0d1117;color:#dce3ee;border:1px solid #2f3a4d;border-radius:5px;padding:4px 6px;width:96px;text-align:right}
select{width:110px;text-align:left}
pre{background:#0b0e13;border:1px solid #232a36;border-radius:6px;padding:8px;max-height:260px;overflow:auto;white-space:pre-wrap;font:11px/1.35 ui-monospace,Menlo,monospace;color:#9fd6b0}
img,video{width:100%;border-radius:6px;background:#000;display:block}
.muted{color:#6b7890;font-size:11px}
.slider{display:flex;gap:8px;align-items:center;margin:8px 0}
input[type=range]{width:100%}
.busy{opacity:.5;pointer-events:none}
</style></head><body>
<h1>🏎️ Ghost Overlay — control panel <span class=muted id=meta></span></h1>
<div class=card style="margin:12px 12px 0">
  <h2>Session / video pairing</h2>
  <div style="display:flex;gap:10px;flex-wrap:wrap;align-items:end">
    <div><div class=muted>Onboard video (DJI)</div><select id=dji style=width:320px></select></div>
    <div><div class=muted>Telemetry (XRK)</div><select id=xrk style=width:320px></select></div>
    <button class=run style=width:130px onclick="analyze()">🔎 Analyze</button>
    <div id=anres class=muted></div>
  </div>
  <div id=lappick style="display:none;margin-top:8px;display:flex;gap:10px;align-items:end;flex-wrap:wrap">
    <div><div class=muted>Hero lap (in video)</div><select id=herolap style=width:200px></select></div>
    <div><div class=muted>Ghost lap (compare)</div><select id=ghostlap style=width:200px></select></div>
    <button class=go style=width:160px onclick="applyPair()">✓ Apply pairing</button>
  </div>
</div>
<div class=wrap>
  <div class=card>
    <h2>Pipeline</h2>
    <div id=steps></div>
    <button class=run onclick="run('all')">▶ Run all</button>
    <h2 style=margin-top:12px>Output</h2>
    <pre id=console>ready.</pre>
  </div>
  <div class=card>
    <h2>Config (params.json)</h2>
    <div id=cfg></div>
    <button class=go onclick="save()">💾 Save config</button>
    <p class=muted>Hover any label for what it does. Save, then Preview / Render.</p>
    <details><summary class=muted style=cursor:pointer>📖 Tuning guide</summary>
      <ol id=guide style="padding-left:18px;color:#9fb0c8;font-size:11px"></ol></details>
  </div>
  <div class=card>
    <h2>Debug preview</h2>
    <div class=slider><input type=range id=fr min=0 value=0 oninput="frlab.textContent=this.value"><span id=frlab>0</span></div>
    <button class=run onclick="prev()">🔍 Preview frame</button>
    <img id=pimg src="" alt="(preview)">
    <h2 style=margin-top:14px>Result video</h2>
    <video id=vid controls></video>
    <button onclick="loadVid()" style=margin-top:6px;text-align:center>↻ Reload video</button>
  </div>
</div>
<script>
const $=id=>document.getElementById(id);
const NUM=['offset','win_start','win_dur','fps','hfov','k1','k2','pitch','roll','yaw','cam_h','fwd','left','look','ghost_lead_m','ghost_t0','ghost_t1'];
let S={},DOC={},LAPS=[];
async function load(){
  DOC=await (await fetch('/api/docs')).json();
  S=await (await fetch('/api/state')).json();
  $('meta').textContent=` · ${S.frames} frames · video ${S.video?'✓':'—'}`;
  $('steps').innerHTML=S.steps.map(s=>`<button onclick="run('${s.id}')">${s.label}</button>`).join('');
  $('fr').max=Math.max(0,S.frames-1);
  const p=S.params, D=DOC.docs||{}; let h='';
  for(const k of NUM){ if(k in p) h+=`<div class=row title="${(D[k]||'').replace(/"/g,'')}"><label>${k}</label><input id="p_${k}" value="${p[k]}"></div>`; }
  h+=`<div class=row title="${D.model||''}"><label>model</label><select id=p_model><option ${p.model=='fisheye'?'selected':''}>fisheye</option><option ${p.model=='pinhole'?'selected':''}>pinhole</option></select></div>`;
  h+=`<div class=row title="${D.ghost_mode||''}"><label>ghost_mode</label><select id=p_ghost_mode><option ${p.ghost_mode=='chase'?'selected':''}>chase</option><option ${p.ghost_mode=='distance'?'selected':''}>distance</option></select></div>`;
  $('cfg').innerHTML=h;
  $('guide').innerHTML=(DOC.tune||[]).map(t=>`<li>${t}</li>`).join('');
  loadSources();
  if(S.video) loadVid();
}
async function loadSources(){
  const s=await (await fetch('/api/sources')).json();
  $('dji').innerHTML=s.djis.map(d=>`<option value="${d.path}" ${d.path==S.params.dji?'selected':''}>${d.name} · ${d.dt} · ${d.dur}s</option>`).join('');
  $('xrk').innerHTML=s.xrks.map(x=>`<option value="${x.path}">${x.folder}/${x.name}</option>`).join('');
}
async function analyze(){
  $('anres').textContent='analyzing (extract + laps + sync, ~20s first time)…';$('lappick').style.display='none';document.body.classList.add('busy');
  const r=await(await fetch('/api/analyze',{method:'POST',body:JSON.stringify({dji:$('dji').value,xrk:$('xrk').value})})).json();
  document.body.classList.remove('busy');
  if(r.error){$('anres').textContent='⚠ '+r.error;return;}
  LAPS=r.laps;
  $('anres').textContent=`sync offset ${r.offset}s (corr ${r.corr}) · ${r.laps.length} laps`;
  const opt=(sel)=>r.laps.map(l=>`<option value="${l.i}" ${l.i==sel?'selected':''}>lap${l.i} · ${l.dur}s @ ${l.t0}s</option>`).join('');
  $('herolap').innerHTML=opt(r.hero);$('ghostlap').innerHTML=opt(r.fastest);
  $('herolap').dataset.off=r.offset;$('lappick').style.display='flex';
}
async function applyPair(){
  $('anres').textContent='applying (build ghost + extract frames)…';document.body.classList.add('busy');
  const r=await(await fetch('/api/apply',{method:'POST',body:JSON.stringify({dji:$('dji').value,xrk:$('xrk').value,
    offset:parseFloat($('herolap').dataset.off),hero:$('herolap').value,ghost:$('ghostlap').value,laps:LAPS})})).json();
  document.body.classList.remove('busy');
  if(r.error){$('anres').textContent='⚠ '+r.error;return;}
  $('console').textContent=r.output;load();
}
function gather(){const o={};for(const k of NUM){const e=$('p_'+k);if(e)o[k]=parseFloat(e.value);}o.model=$('p_model').value;o.ghost_mode=$('p_ghost_mode').value;return o;}
async function save(){await fetch('/api/params',{method:'POST',body:JSON.stringify(gather())});flash('config saved');}
async function run(id){const c=$('console');c.textContent='running '+id+' …';document.body.classList.add('busy');
  const r=await(await fetch('/api/run',{method:'POST',body:JSON.stringify({step:id})})).json();
  c.textContent=r.output;document.body.classList.remove('busy');load();if(id=='all'||id=='encode')loadVid();}
async function prev(){await save();$('pimg').src='/api/preview?frame='+$('fr').value+'&t='+Date.now();}
function loadVid(){$('vid').src='/video?t='+Date.now();$('vid').load();}
function flash(m){const c=$('console');c.textContent=m;}
load();
</script></body></html>"""

if __name__=='__main__':
    print(f"Ghost-overlay control panel → http://localhost:{PORT}  (Ctrl-C to stop)")
    ThreadingHTTPServer(('127.0.0.1',PORT),H).serve_forever()
