"""The task layer must report honest numbers: a task that says success must
actually have achieved the goal, measured independently of the task's own code."""
import sys, time
sys.path.insert(0, ".")
import numpy as np, mujoco
from litsim import tasks

print("=== arm-reach, 5 seeds ===")
res = []
for seed in range(5):
    env = tasks.make("arm-reach", seed=seed)
    t0 = time.perf_counter()
    rep = env.run()
    el = time.perf_counter() - t0
    # independent check of the reported error
    err = float(np.linalg.norm(env.scene.data.site_xpos[0] - env.target))
    print("  seed %d: success %s, err %.4f m (reported %s), %.2f s sim in %.2f s wall"
          % (seed, rep["success"], err, rep["detail"]["hand_error_m"], rep["sim_seconds"], el), flush=True)
    res.append((rep["success"], err))
print("  %d/%d succeeded" % (sum(1 for s, _ in res if s), len(res)), flush=True)

print("\n=== cartpole-swingup, 5 seeds, energy controller ===")
up_ok = []
for seed in range(5):
    env = tasks.make("cartpole-swingup", seed=seed)
    rep = env.run()
    th = float(env.q[1])
    off = abs(float(((th + np.pi) % (2 * np.pi)) - np.pi))
    print("  seed %d: success %s, %.3f rad off upright, cart %+.2f m, reward %.2f"
          % (seed, rep["success"], off, float(env.q[0]), rep["reward"]), flush=True)
    up_ok.append(off)
print("  best %.3f rad off upright" % min(up_ok), flush=True)
