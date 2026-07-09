"""Manual nudge / align UI for the ghost overlay (the F1-style "align by hand" step).

Live sliders for sync offset + camera mount + lens, on a scrubbable frame.
What you see is exactly what the batch renderer produces (shared params.json + ghost_render).
Click SAVE to write params.json, then re-run the batch render.

Run on a machine with a display:
    ~/miniconda3/bin/python align_ui.py
"""
import glob, os, numpy as np
import matplotlib; matplotlib.use('TkAgg')   # interactive backend
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, RadioButtons
from PIL import Image, ImageDraw
from render import build_interp
import ghost_render as GR
import params as P

FRAMES=sorted(glob.glob('frames/f_*.jpg'))
GHOST='data/ghost_lap.npz'

def render_one(p, fi):
    """Render a single frame index to a PIL image using the batch renderer's own logic."""
    out='out/_preview'; os.makedirs(out,exist_ok=True)
    GR.render(p, 'frames', out, indices=[fi], ghost_path=GHOST if os.path.exists(GHOST) else None)
    return Image.open(os.path.join(out, os.path.basename(FRAMES[fi])))

def main():
    p=P.load()
    fig,ax=plt.subplots(figsize=(11,7)); plt.subplots_adjust(left=0.30,bottom=0.06,top=0.99)
    state={'fi':250}
    im_artist=ax.imshow(render_one(p,state['fi'])); ax.axis('off')

    sliders={}
    specs=[('offset',40,56,0.05),('hfov',90,170,1),('pitch',-30,20,0.5),('roll',-15,15,0.5),
           ('yaw',-25,25,0.5),('cam_h',0.3,3.5,0.05),('left',-1.0,1.0,0.02),('fwd',-1.0,1.0,0.02),
           ('k1',-0.5,0.5,0.01),('k2',-0.3,0.3,0.01),('ghost_lead_m',0,40,1),('look',8,40,1)]
    for i,(k,lo,hi,st) in enumerate(specs):
        a=plt.axes([0.05,0.92-i*0.058,0.20,0.03])
        sliders[k]=Slider(a,k,lo,hi,valinit=float(p.get(k,lo)),valstep=st)
    fax=plt.axes([0.05,0.92-len(specs)*0.058,0.20,0.03])
    fslider=Slider(fax,'frame',0,len(FRAMES)-1,valinit=state['fi'],valstep=1)
    rax=plt.axes([0.05,0.06,0.10,0.10]); radio=RadioButtons(rax,('chase','distance'),
                 active=0 if p.get('ghost_mode','chase')=='chase' else 1)

    def redraw(_=None):
        for k,s in sliders.items(): p[k]=s.val
        p['ghost_mode']=radio.value_selected
        state['fi']=int(fslider.val)
        im_artist.set_data(np.asarray(render_one(p,state['fi'])))
        fig.canvas.draw_idle()
    for s in sliders.values(): s.on_changed(redraw)
    fslider.on_changed(redraw); radio.on_clicked(redraw)

    sax=plt.axes([0.05,0.005,0.08,0.04]); btn=Button(sax,'SAVE')
    def save(_):
        for k,s in sliders.items(): p[k]=s.val
        p['ghost_mode']=radio.value_selected; P.save(p); print('saved params.json:',{k:round(p[k],3) for k in sliders})
    btn.on_clicked(save)
    print("Nudge sliders -> live preview. SAVE writes params.json, then run: python ghost_render.py --ghost_path data/ghost_lap.npz")
    plt.show()

if __name__=='__main__': main()
