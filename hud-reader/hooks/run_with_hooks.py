import runpy, sys
sys.path.insert(0, "/hud-hooks")
import run1_hooks  # noqa: F401 (audio eager attn, 280 soft tokens)
import hud_mask; hud_mask.install()
import smpo_mask; smpo_mask.install()
script = sys.argv[1]; sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
