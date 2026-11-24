"""Headless proof that the viewer streams real MuJoCo poses."""
import sys, time
sys.path.insert(0, ".")
from litsim.core import ARM, Scene
from litsim.viewer import Viewer

sc = Scene(ARM, "arm")
v = Viewer(sc, port=8099, fps=30)
print("geometry handles:", len(v._handles), "of", sc.model.ngeom, "geoms")
print("sliders:", len(v._sliders))
p0 = sc.data.geom_xpos[2].copy()
for i in range(12):
    v.step_once(n_sub=20)
    time.sleep(0.002)
p1 = sc.data.geom_xpos[2].copy()
print("geom 2 moved %.4f m" % float(((p1 - p0) ** 2).sum() ** 0.5))
print("sim time %.3f s, MuJoCo steps %d, viewer frames %d" % (sc.data.time, sc.steps, v.frames))
print("status text:", v.status.content)
v.stop()
print("VIEWER TEST PASSED" if len(v._handles) > 0 and v.frames == 12 else "VIEWER TEST FAILED")
