import sys, time, json, numpy as np
sys.path.insert(0, ".")
import mujoco
from litsim import tasks

for name in sorted(tasks.TASKS):
    env = tasks.make(name, seed=1)
    print("=== %-18s robot=%-10s nu=%d nq=%d ===" % (name, env.robot, env.scene.nu, env.scene.nq))
    t0 = time.perf_counter()
    try:
        rep = env.run()
    except Exception as e:
        import traceback; traceback.print_exc()
        continue
    wall = time.perf_counter() - t0
    print(json.dumps(rep), "| wall %.2f s, %.0fx realtime" % (wall, rep["sim_seconds"] / wall))
    print("    first action:", env.controller(env))
