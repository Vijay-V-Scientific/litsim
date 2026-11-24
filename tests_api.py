import inspect, viser
api = viser.SceneApi
for fn in ["add_box", "add_icosphere", "add_cylinder", "add_grid"]:
    print(fn, str(inspect.signature(getattr(api, fn)))[:300], "\n")
g = viser.GuiApi
for fn in ["add_slider", "set_switch", "add_markdown", "get_switch"]:
    print("gui." + fn, "exists" if hasattr(g, fn) else "MISSING",
          str(inspect.signature(getattr(g, fn)))[:220] if hasattr(g, fn) else "", "\n")
import mujoco
print("mujoco geom names:", [n for n in dir(mujoco.mjtGeom) if "mjGEOM" in n][:8])
m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="capsule" size="0.02 0.3"/></worldbody></mujoco>')
print("geom_type dtype:", m.geom_type.dtype, "value:", m.geom_type)
print("mjtGeom(int) works:", mujoco.mjtGeom(int(m.geom_type[0])))
