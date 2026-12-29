"""Preserve the reference Qwen, convolution and MLP paths."""
from pathlib import Path
import sys
HERE14=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE14.parent/"13_mlp"))
from fast13 import *
