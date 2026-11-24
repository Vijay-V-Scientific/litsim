"""plan_s=5 got 3/5 open-loop; the missing 2/5 drift off the plan. Receding
horizon (replan from cold when the live state has drifted more than drift_tol)
should catch them - at the cost of repeated 25-second searches. Sweep the
tolerance: too tight replans constantly (slow, and replanning near-vertical can
fail to see why the pole is there); too loose = open-loop again. Report success
and wall time per setting."""
import math, sys, time
sys.path.insert(0, ".")
from litsim.tasks import CartpoleSwingUp
from litsim.planners import SwingupILQR

for tol in (0.15, 0.3, 0.6):
    print("=== plan_s=5.0 drift_tol=%.2f ===" % tol, flush=True)
    wins, wt = 0, 0.0
    for seed in range(5):
        t0 = time.perf_counter()
        env = CartpoleSwingUp(seed=seed,
                              controller=SwingupILQR(plan_s=5.0, drift_tol=tol))
        rep = env.run()
        el = time.perf_counter()-t0; wt += el; wins += rep["success"]
        print("  seed %d: %-5s %-55s reward %5.2f wall %3.0f s" %
              (seed, rep["success"], rep["detail"], rep["reward"], el), flush=True)
    print("  %d/5 succeeded, %.0f s total" % (wins, wt), flush=True)
