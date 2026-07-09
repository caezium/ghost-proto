import sys, csv
from pyosmogps.mp4_manager import MP4Manager
from pyosmogps.dji_pb2 import GenericMessage
f=sys.argv[1]; out=sys.argv[2]
msg=GenericMessage(); msg.ParseFromString(MP4Manager(f).get_metadata())
n=len(msg.gps_info)
with open(out,'w',newline='') as fh:
    w=csv.writer(fh); w.writerow(['i','t','gx','gy','gz','ax','ay','az'])
    for i,g in enumerate(msg.gps_info):
        a1=g.camera_info.accelerometer1; a2=g.camera_info.accelerometer2
        w.writerow([i, i/50.0, a1.x,a1.y,a1.z, a2.x,a2.y,a2.z])
print(f"{n} frames -> {out}")
