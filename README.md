# LitSim

A **light** MuJoCo simulation, control and task layer for robotics research.
Same engine as the big simulators — [MuJoCo](https://mujoco.org) — wrapped in
a few hundred readable lines so you can run real physics, design controllers
and benchmark them on a laptop, headless, beside everything else you have
open. No GPU, no cloud, no GUI toolkit.

## Install

```bash
pip install litsim            # engine + numpy + scipy
pip install 'litsim[viewer]'  # + a browser viewer you open on localhost
```

The library itself is 28 KB. A clean install is about 317 MB on disk — it is
the engine and the two scientific libraries, not LitSim (`mujoco` 53 MB,
`numpy` 43 MB, `scipy` 139 MB). Runtime is the number that matters for a
laptop: `import litsim` peaks at **48 MiB** and steps at **tens of thousands
of times real time** (see below). SciPy is only pulled in by the model-derived
LQR helper; the core scene stepper needs just MuJoCo + NumPy.

## In five lines

```python
import litsim

env = litsim.make("cartpole-swingup", seed=0)
report = env.run()                  # plans the swing-up, then holds it
print(report["success"], report["detail"])
```

Everything is a `Scene` (step / reset / read state), a robot library of MJCF
text you can edit, a control toolbox (linearise, LQR, damped-least-squares IK,
iLQR) and gym-style tasks:

```python
import litsim
from litsim import control

env = litsim.make("arm-reach", seed=1)
K, _ = control.lqr_gain(env.scene.model, env.scene.data)   # a gain, from the model
```

## Benchmark (`litsim bench`, CPU, one core)

Measured on the reference laptop (cartpole 5087x realtime, all robots ~50 MiB
resident). This is what makes LitSim usable alongside a language model rather
than instead of it.

| robot     | DoF | actuators | realtime | steps/s | RSS |
|-----------|----:|----------:|---------:|--------:|----:|
| cartpole  |   2 |         1 |   5087x  | 508 660 | 50 MiB |
| arm       |   3 |         3 |    731x  | 365 700 | 51 MiB |
| quadrotor |   7 |         4 |    319x  | 159 357 | 51 MiB |
| quadruped |  15 |         8 |    344x  | 172 262 | 51 MiB |

## Command line

```bash
litsim info                       # version, robots, tasks
litsim bench                      # the table above
litsim run cartpole-swingup --seed 0    # headless, JSON report, exit 0 on success
litsim demo arm-reach --port 8080       # watch it in your browser
```

## Design

LitSim is deliberately small and boring in the right places. It is built on
an open-source model and an open-source engine (MuJoCo, Apache-2.0) and adds
only what a researcher keeps rewriting: a stateful scene, a controller
toolbox that derives its gains from the model rather than hard-coding them,
and tasks that report honestly (a swing-up counts as solved when the *real*
simulator, replayed open-loop, reaches upright — not when the planner's own
optimistic cost says so).

* `litsim.core`    - `Scene`, the robot MJCF, benchmarking
* `litsim.robots`  - cartpole, planar arm, quadrotor, quadruped (edit the text)
* `litsim.control` - `linearise`, `lqr_gain`, `dls_ik`, `ilqr`, `plan_multistart`
* `litsim.tasks`   - `Task`, `CartpoleSwingUp`, `ArmReach`, gym-style drive
* `litsim.planners`- model-predictive iLQR controllers
* `litsim.viewer`  - optional browser view (viser), imported lazily

MIT licensed. Made by V-Scientific — <https://vijay-v-scientific.com>.
