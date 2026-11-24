import inspect, viser
g = viser.GuiApi
print("GuiApi:", [n for n in dir(g) if not n.startswith('_')])
print()
for fn in ["add_button", "add_checkbox", "add_folder", "add_markdown", "set_tab_content"]:
    if hasattr(g, fn):
        print(fn, str(inspect.signature(getattr(g, fn)))[:200])
print()
print("GuiMarkdownHandle:", [n for n in dir(viser.GuiMarkdownHandle) if not n.startswith('_')])
print("GuiCheckboxHandle:", [n for n in dir(viser.GuiCheckboxHandle) if not n.startswith('_')])
print("GuiButtonHandle:", [n for n in dir(viser.GuiButtonHandle) if not n.startswith('_')])
print("FrameHandle:", [n for n in dir(viser.FrameHandle) if not n.startswith('_')])
import numpy as np
print("RgbTuple doc:", viser.RgbTupleOrArray)
vs = viser.ViserServer.__init__
print("ViserServer init:", str(inspect.signature(vs))[:300])
