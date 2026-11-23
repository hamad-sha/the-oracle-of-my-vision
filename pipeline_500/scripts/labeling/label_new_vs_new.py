import runpy
import sys
from pathlib import Path

sys.argv = [sys.argv[0], "newnew"] + sys.argv[1:]
runpy.run_path(str(Path(__file__).with_name("labeling_app_500.py")), run_name="__main__")
