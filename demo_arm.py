import sys, time
sys.path.insert(0, ".")
from litsim.core import ARM, Scene
from litsim.viewer import Viewer

sc = Scene(ARM, "3-link arm")
v = Viewer(sc, port=8099, fps=30).start()
print("serving on", v.url, flush=True)
time.sleep(600)
