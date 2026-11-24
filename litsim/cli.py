"""LitSim command line: litsim info | bench | run TASK | demo TASK.

No third-party argparse dependency, so `pip install litsim` pulls in only
the engine. `demo` is the only command that needs viser (the browser view)."""
from __future__ import annotations

import argparse
import sys
import time


def _cmd_info(_args) -> int:
    import mujoco, numpy, litsim
    print(f"LitSim {litsim.__version__}  (MuJoCo {mujoco.__version__}, NumPy {numpy.__version__})")
    print(f"robots : {', '.join(litsim.robots.LIBRARY)}")
    print(f"tasks  : {', '.join(litsim.TASKS)}")
    print("Run a task:   litsim run cartpole-swingup --seed 0")
    print("Benchmark :   litsim bench")
    print("Watch it  :   litsim demo arm-reach --port 8080")
    print("Sim-to-real:   litsim sim2real   (bridge + domain randomisation demo)")
    return 0


def _cmd_bench(_args) -> int:
    from .core import bench
    from . import robots
    print(f"{'robot':<12}{'dof':>5}{'act':>5}{'realtime':>11}{'steps/s':>10}{'MiB':>8}")
    for name in robots.LIBRARY:
        b = bench(robots.LIBRARY[name], name)
        print(f"{name:<12}{b['dof']:>5}{b['actuators']:>5}"
              f"{b['realtime_factor']:>10.0f}x{b['steps_per_sec']:>10}"
              f"{b['rss_mib_after']:>8.0f}")
    return 0


def _cmd_run(args) -> int:
    import json
    t0 = time.perf_counter()
    env = _make(args.task, args.seed)
    report = env.run()
    wall = time.perf_counter() - t0
    report["wall_seconds"] = round(wall, 2)
    print(json.dumps(report, indent=2))
    return 0 if report["success"] else 1


def _cmd_demo(args) -> int:
    from .core import Scene
    from . import robots
    env = _make(args.task, args.seed)
    try:
        from .viewer import Viewer
    except Exception as exc:
        sys.exit(f"The demo needs the viewer extra:  pip install 'litsim[viewer]'\n({exc})")
    v = Viewer(env.scene, port=args.port).start()
    print(f"serving {args.task} on {v.url}  (Ctrl-C to stop)")
    if args.seconds:
        time.sleep(args.seconds)
        return 0
    try:
        while True:
            env.step()
    except KeyboardInterrupt:
        print("\nstopped")
    return 0


def _cmd_sim2real(args) -> int:
    from .sim2real import run_demo
    r = run_demo(seeds=args.worlds)
    ok = r["effects_all_hold"] and r["random_wins"] == r["random_total"]
    return 0 if ok else 1


def _make(task: str, seed: int):
    if task in __import__("litsim").TASKS:
        from .tasks import make
        return make(task, seed=seed)
    sys.exit(f"unknown task {task!r}; choose from: {', '.join(__import__('litsim').TASKS)}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="litsim", description="Light robot simulation.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info", help="version, robots and tasks").set_defaults(func=_cmd_info)
    sub.add_parser("bench", help="step rate and memory of every robot").set_defaults(func=_cmd_bench)
    r = sub.add_parser("run", help="plan and run a task headless")
    r.add_argument("task"); r.add_argument("--seed", type=int, default=0)
    r.set_defaults(func=_cmd_run)
    d = sub.add_parser("demo", help="run a task in the browser viewer")
    d.add_argument("task"); d.add_argument("--seed", type=int, default=0)
    d.add_argument("--port", type=int, default=8080); d.add_argument("--seconds", type=float, default=0)
    d.set_defaults(func=_cmd_demo)
    s = sub.add_parser("sim2real", help="the worked sim-to-real example (bridge + domain randomisation)")
    s.add_argument("--worlds", type=int, default=20, help="randomised worlds to try")
    s.set_defaults(func=_cmd_sim2real)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
