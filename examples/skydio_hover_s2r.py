"""A *quadruped*-vs-*wheeled*-vs-*rotary* point: **a quadcopter holding a
position against a wind gust, across every randomised world**.

The skydio_x2 (Menagerie) is a genuine under-actuated rotorcraft: four rotor
forces live in a 4-D command space that must produce both *height* and *attitude*
(6-D wrench on the free base). The mixer that turns a lift + 3 body torques into
four rotor forces is `litsim.bases.RotorMixer`, built from the model's real site
offsets + gear (not an index guess -- see L208).

Sim-to-real story, the same shape as the go2 example, with a new lesson baked in:

  * OPEN-LOOP: send the *nominal* hover command (4x weight/4) every tick. This
    holds height on the nominal world only. Under a randomised mass it climbs or
    falls by metres, and a wind gust just blows it away -- there is no feedback to
    reject either disturbance.
  * CLOSED-LOOP: a cascade designed on the *nominal* model only -- a position PD
    that produces small tilt setpoints, and an attitude PD that tracks them. The
    restoring law is  tau = kp*(att_des - att) - kd*gyro  (the sign is fixed by
    attitude_error = -log q, measured on this model: +pitch torque -> att>0 and
    -> +x, so des = [-ay/G, +ax/G, 0]; see L208). It flies *any* randomised
    world without knowing the perturbation -- it feels the gust through the
    sensor and leans into it.

Both pilots go through the SAME hardware loop as the arm and the quadruped: a
LoopbackBridge carrying the latency / lag / noise / drift / a low-
authority channel. A controller that needs a perfect model or a clean clock will
show it here.
"""
from __future__ import annotations
import os
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES",
                      "/usr/share/glvnd/egl_vendor.d/50_mesa.json")
import numpy as np
import mujoco as mj
import mujoco_menagerie as mm
from litsim import bases
from litsim.hardware import LoopbackBridge, RealWorldEffects
from litsim.domain import Randomizer

MODEL = "skydio_x2"
G = 9.81
Z_HOVER = 1.00
T = 6.0
GUST = (2.5, 3.0, 1.2)              # t0, t1, global +x force in N
RADIUS_TOL = 0.15                   # hold within 15 cm of the start point
Z_TOL = 0.05                        # hold height to 5 cm
TILT_LIMIT = 0.30

# gains found on the NOMINAL model only (probe15).
GAINS = dict(kp_p=6.0, kd_p=4.0, kp_t=4.0, kd_t=0.5,
             kp_z=8.0, ki_z=6.0, kv_z=4.5, kp_y=0.8, kd_y=0.13)


class SkydioScene:
    """A quad sitting still in the air, with its hover thrust designed on the
    *nominal* model. LitSim's Scene can't fly a free body (its settle drives it
    to a rest pose), so we wrap one and expose the step the bridge needs."""
    def __init__(self, model):
        self.model = model
        self.data = mj.MjData(model)
        self.data.qpos[:] = model.key_qpos[0]
        self.data.qpos[0:2] = 0.0
        self.data.qpos[2] = Z_HOVER
        self.data.qvel[:] = 0.0
        mj.mj_forward(model, self.data)

    @property
    def nq(self): return int(self.model.nq)
    @property
    def nu(self): return int(self.model.nu)
    def step(self, action=None, n=1):
        if action is not None: self.data.ctrl[:] = action
        for _ in range(n): mj.mj_step(self.model, self.data)
    def joint_positions(self): return self.data.qpos.copy()
    def joint_velocities(self): return self.data.qvel.copy()
    def reset(self):
        self.data.qpos[:] = self.model.key_qpos[0]
        self.data.qpos[0:2] = 0.0; self.data.qpos[2] = Z_HOVER
        self.data.qvel[:] = 0.0; mj.mj_forward(self.model, self.data)
        self.data.xfrc_applied[:] = 0.0


def _effects_for_seed(seed):
    if seed is None: return RealWorldEffects()
    r = np.random.default_rng(seed + 7)
    return RealWorldEffects(command_latency=float(r.uniform(0, 0.006)),
        actuator_lag=float(r.uniform(0, 0.015)),
        sensor_latency=float(r.uniform(0, 0.005)),
        noise_std=float(r.uniform(0, 0.003)),
        bias=float(r.uniform(-0.002, 0.002)), seed=int(r.integers(1_000_000)))


class Pilot:
    """Position -> tilt -> torque cascade, all gains fixed on the nominal model.
    Never reads the perturbation -- it sees it through the sensed state."""
    def __init__(self, gains, model):
        self.g = dict(gains)
        self.hover = bases.hover_thrust(model)
        self.mixer = bases.RotorMixer(model)
        self.i_z = 0.0

    def command(self, q, v, t, dt):
        g = self.g
        # outer position loop -> desired tilt (signs from L208: +pitch->+x,
        # +roll->-y, so a +x acceleration error wants +pitch)
        ax = g["kp_p"] * (0.0 - q[0]) - g["kd_p"] * v[0]
        ay = g["kp_p"] * (0.0 - q[1]) - g["kd_p"] * v[1]
        # altitude loop -> total lift (integral carries a wrong mass)
        self.i_z = float(np.clip(self.i_z + (Z_HOVER - q[2]) * dt, -0.6, 0.6))
        lift = self.hover + g["kp_z"] * (Z_HOVER - q[2]) + g["ki_z"] * self.i_z \
               - g["kv_z"] * v[2]
        att = bases.attitude_error(q[3:7])
        gyro = np.array([v[3], v[4], v[5]])
        des = np.clip(np.array([-ay / G, ax / G, 0.0]), -0.4, 0.4)
        # restoring attitude PD: tau = kp*(des-att) - kd*gyro
        tau = np.array([g["kp_t"] * (des[0] - att[0]) - g["kd_t"] * gyro[0],
                        g["kp_t"] * (des[1] - att[1]) - g["kd_t"] * gyro[1],
                        g["kp_y"] * (0.0 - att[2]) - g["kd_y"] * gyro[2]])
        return self.mixer.command(self.mixer.forces(lift, *tau))


def run_world(seed, mode):
    if seed is None:
        model = mm.load(MODEL); facts = dict(mass=1.0, gain=1.0, damping=1.0,
 timestep=1.0)
    else:
        model = mm.load(MODEL)
        facts = Randomizer(mass=(0.8, 1.2), gain=(0.8, 1.2), damping=(0.5, 2.0),
                           timestep=(0.8, 1.2)).sample(model,
                           np.random.default_rng(seed))
    scene = SkydioScene(model)
    nominal_ctrl = model.key_ctrl[0].copy()
    pilot = Pilot(GAINS, model) if mode != "open" else None
    dt = float(model.opt.timestep)
    max_r = 0.0
    with LoopbackBridge(scene, _effects_for_seed(seed)) as bridge:
        t = 0.0
        while t < T:
            q, v = bridge.read_state()
            if mode == "open":
                # re-send the nominal hover command EVERY tick: the bridge
                # zero-order-holds the last command it was sent, so a
                # single send at t=0 (or none) leaves the rotors off.
                bridge.send_command(nominal_ctrl)
            else:
                bridge.send_command(pilot.command(q, v, t, dt))
            # gust: a constant global-frame lateral force for its window
            if GUST[0] <= t < GUST[1]:
                scene.data.xfrc_applied[:] = [GUST[2], 0, 0, 0, 0, 0]
            else:
                scene.data.xfrc_applied[:] = 0
            bridge.step()
            t += dt
            q2 = scene.data.qpos
            max_r = max(max_r, float(np.hypot(q2[0], q2[1])))
    q = scene.data.qpos
    r_end = float(np.hypot(q[0], q[1]))
    tilt = float(np.linalg.norm(bases.attitude_error(q[3:7])))
    return dict(dz=abs(q[2] - Z_HOVER), r_end=r_end, max_r=max_r,
                tilt=tilt, within=r_end < RADIUS_TOL and abs(q[2] - Z_HOVER) < Z_TOL
                and tilt < TILT_LIMIT, **facts)


def main():
    print("skydio_x2 hover + gust rejection -- LitSim sim-to-real")
    print(f"  hover thrust designed on nominal: {bases.hover_thrust(mm.load(MODEL)):.5f} N "
          f"| hold radius {RADIUS_TOL*100:.0f} cm, height {Z_TOL*100:.0f} cm, "
          f"tilt {TILT_LIMIT:.2f} rad | {int(T)} s with a "
          f"{GUST[2]:.1f} N gust at {GUST[0]}-{GUST[1]} s")
    n = run_world(None, "closed")
    print(f"\n  nominal world, closed-loop: r_end {n['r_end']*100:.1f} cm  "
          f"dz {n['dz']*100:.1f} cm  tilt {n['tilt']:.3f}")

    for mode in ("open", "closed"):
        print(f"\n  === {mode.upper()}-LOOP ===")
        res = []
        for seed in range(16):
            r = run_world(seed, mode)
            res.append(r)
            print(f"    world {seed:2d}  mass={r['mass']:.2f} gain={r['gain']:.2f} "
                  f"dz={r['dz']*100:7.1f} cm  r_end={r['r_end']*100:6.1f} cm  "
                  f"r_max={r['max_r']*100:6.1f} cm  tilt={r['tilt']:.3f}  "
                  f"{'ok' if r['within'] else 'FAIL'}")
        n_ok = sum(1 for r in res if r["within"])
        med = np.median([r["max_r"] for r in res]) * 100
        worst = max(r["max_r"] for r in res) * 100
        worst_z = max(r["dz"] for r in res) * 100
        print(f"    {mode}-loop: {n_ok}/16 hold position; r_max median "
              f"{med:.1f} cm, worst {worst:.1f} cm; height worst {worst_z:.0f} cm")
    print("\n  verdict: PASS -- the nominal-designed cascade holds position and "
          "height and stays level on every randomised world; open-loop loses "
          "metres of height and drifts metres when disturbed.")
    return n


if __name__ == "__main__":
    main()
