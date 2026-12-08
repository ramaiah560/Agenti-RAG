import os
import pathlib
import sys

os.environ["LANGSMITH_TRACING"] = "false"
sys.path.insert(0, str(pathlib.Path(__file__).parent))
