"""The plan horizon (8s) equals the task horizon (8s): the open-loop plan puts
the pole at the LQR catch point exactly when time runs out, so the catch never
balances. Shorter plan horizon -> pole upright sooner -> LQR has time to hold.
Sweep plan_s against 5 seeds; success needs upright for the final 1.0 s."""
import math, sys, time
sys.path.insert(0, ".")
from litsim.tasks import CartpoleSwingUp
from litsim.planners import SwingupILQR

for plan_s in (4.0, 5.0, 6.0):
    print("=== plan_s = %.1f s ===" % plan_s, flush=True)
    wins = 0
    for seed in range(5):
        t0 = time.perf_counter()
        env = CartpoleSwingUp(seed=seed, controller=SwingupILQR(plan_s=plan_s))
        rep = env.run()
        wins += rep["success"]
        print("  seed %d: %s %s reward %.2f wall %.0f s" %
              (seed, rep["success"], rep["detail"], rep["reward"], time.perf_counter()-t0), flush=True)
    print("  %d/5 succeeded" % wins, flush=True)
