"""Tests for examples/videokit.py — fonts, the ffmpeg Writer (a real tiny MP4
plus its poster) and the HUD/footer text. No MuJoCo: these are drawing and
process plumbing only, so they are fast."""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import sys, tempfile, unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
import numpy as np
from PIL import Image

import videokit
from videokit import Writer, font, hud, footer, CW, CH, BGC


def _canvas():
    return Image.new("RGB", (CW, CH), BGC)


class TestFont(unittest.TestCase):
    def test_font_loads_bold_and_regular(self):
        self.assertTrue(hasattr(font(20), "getbbox"))
        self.assertTrue(hasattr(font(20, bold=False), "getbbox"))


class TestWriter(unittest.TestCase):
    def test_writes_a_nonempty_mp4_and_poster(self):
        with tempfile.TemporaryDirectory() as td:
            old_post = videokit.POST
            videokit.POST = Path(td)
            try:
                w = Writer(Path(td) / "vitest_writer.mp4")
                for _ in range(3):
                    w.emit(_canvas())
                w.close()
                self.assertEqual(w.frames, 3)
                mp4 = Path(td) / "vitest_writer.mp4"
                self.assertTrue(mp4.exists())
                self.assertGreater(mp4.stat().st_size, 0)
                self.assertTrue((videokit.POST / "vitest_writer-poster.jpg").exists())
            finally:
                videokit.POST = old_post


class TestHud(unittest.TestCase):
    def test_hud_and_footer_draw_in_place(self):
        meta = dict(title="T", sub="S", metric="err", fmt=lambda e: f"{e:.1f} mm",
                    lL="L", lR="R", foot="x {0} y {1}", tolL=5.0, tolR=5.0)
        c, dr = _canvas(), None
        from PIL import ImageDraw
        dr = ImageDraw.Draw(c)
        hud(dr, meta, 2.0, 9.0, True, False)      # green left, red right
        footer(dr, meta, 2.0, 9.0)
        self.assertEqual(c.size, (CW, CH))


if __name__ == "__main__":
    unittest.main()
