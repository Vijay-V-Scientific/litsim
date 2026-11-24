# LitSim

A **light** MuJoCo simulation, control and task layer for robotics research.
Same engine as the big simulators — [MuJoCo](https://mujoco.org) — wrapped in
a few hundred readable lines so you can run real physics, design controllers
and benchmark them on a laptop, headless, beside everything else you have
open. No GPU, no cloud, no GUI toolkit. And it is **sim-to-real ready**: the
controller you design in simulation is the one that runs on hardware.

## Install

```bash
pip install litsim            # engine + numpy + scipy
pip install 'litsim[viewer]'  # + a browser viewer you open on localhost
pip install 'litsim[serial]'  # + talk to a real board over /dev/tty*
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

## Sim-to-real (the bit the light simulators usually leave out)

Design a controller in clean simulation, then deploy the *same* code on a
robot that lies to you — late commands, laggy motors, noisy biased sensors.
The bridge hides physics behind real hardware behaviour; the controller only
ever sees delayed, imperfect state:

```python
from litsim import Scene, CARTPOLE, design_balance_gain, balance_episode
from litsim import RealWorldEffects

K = design_balance_gain()["K"]        # one gain, designed on the clean model
effects = RealWorldEffects(command_latency=0.005, actuator_lag=0.008, noise_std=0.002)
report = balance_episode(Scene(CARTPOLE), effects, K=K)   # runs through the bridge
print(report["holds"], report["end_deg"])                 # True, ~0 deg off upright
```

To run on a real Arduino / RP2040 / ESP32, swap the transport — the controller
does not change one line:

```python
from litsim.hardware import SerialBridge
br = SerialBridge("/dev/ttyACM0", 115200)      # same send_command / read_state
```

The wire format is one tiny line protocol, mirrored byte-for-byte by
[`firmware/litsim_serial.ino`](firmware/litsim_serial.ino):

```
host -> robot   C <u0> <u1> ...          command (a force per actuator)
robot -> host   S <q0> ... <v0> ...       state (positions then velocities)
```

**Domain randomisation** makes the claim honest: `litsim.domain.Randomizer`
resamples masses, damping, actuator gain and timestep every episode, plus the
real-world effects. A controller that works across those worlds is ready for
the real one, which is just another sample. Run the full demonstration:

```bash
litsim sim2real
```

Measured on this laptop (one CPU core, no board):

```
[a] one gain, through the bridge, against every real-world effect: 6/6 hold upright
[b] the same gain, dropped into 20 randomised worlds:            20/20 balance
```

That is the whole argument: **one LQR gain, designed once on the nominal
model, balances the cartpole through the bridge under command latency, motor
lag, sensor noise and deadzone — and across 20 physical worlds it never saw.**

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
litsim sim2real                   # bridge + domain-randomisation proof, printed
```

## Design

LitSim is deliberately small and boring in the right places. It is built on
an open-source model and an open-source engine (MuJoCo, Apache-2.0) and adds
only what a researcher keeps rewriting: a stateful scene, a controller
toolbox that derives its gains from the model rather than hard-coding them,
tasks that report honestly (a swing-up counts as solved when the *real*
simulator, replayed open-loop, reaches upright — not when the planner's own
optimistic cost says so), and a hardware bridge that does not pretend the
real world is clean.

* `litsim.core`    - `Scene`, the robot MJCF, benchmarking
* `litsim.robots`  - cartpole, planar arm, quadrotor, quadruped (edit the text)
* `litsim.control` - `linearise`, `lqr_gain`, `dls_ik`, `ilqr`, `plan_multistart`
* `litsim.tasks`   - `Task`, `CartpoleSwingUp`, `ArmReach`, gym-style drive
* `litsim.planners`- model-predictive iLQR controllers
* `litsim.hardware`- the sim-to-real bridge: loopback robot + serial transport
* `litsim.domain`  - domain randomisation over model parameters and effects
* `litsim.sim2real`- the worked example above, as a runnable module
* `litsim.viewer`  - optional browser view (viser), imported lazily

MIT licensed. Made by V-Scientific — <https://vijay-v-scientific.com>.
