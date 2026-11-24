"""Every robot in the library must load, simulate and stay finite. Cheap gate:
a model that cannot step one second is not in the library."""
import sys, time
sys.path.insert(0, ".")
import numpy as np, mujoco
from litsim import robots
from litsim.core import Scene

for name, xml in robots.LIBRARY.items():
    m = mujoco.MjModel.from_xml_string(xml)
    s = Scene(xml, name)
    nq, nv, nu = m.nq, m.nv, m.nu
    rng = np.random.default_rng(0)
    s.data.qpos[:] = np.clip(s.data.qpos + 0.05 * rng.standard_normal(nq), -1, 1)
    s.data.ctrl[:] = 0.5 * rng.standard_normal(nu) if nu else 0
    t0 = time.perf_counter()
    steps = int(1.0 / m.opt.timestep)
    for _ in range(steps):
        s.step(np.zeros(nu) if nu else None)
    el = time.perf_counter() - t0
    ok = np.all(np.isfinite(s.data.qpos)) and np.all(np.isfinite(s.data.qvel))
    print("%-10s nq %2d nv %2d nu %2d | 1.0 s sim in %.3f s wall = %5.0fx realtime"
          "  z_trunk %s | %s"
          % (name, nq, nv, nu, el, 1.0 / el,
             np.round(s.data.xpos[1], 3) if m.nbody > 1 else "-",
             "finite" if ok else "NON-FINITE"), flush=True)
    print("           joint limits (first 3): %s" % np.round(m.jnt_range[:3], 3), flush=True)
