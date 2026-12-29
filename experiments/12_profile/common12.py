"""Shared baseline for attention and decoder checks."""
from pathlib import Path
import sys
HERE12=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE12.parent/"11_conv"))
from common11 import *
from candidate11 import prepare11,load11
from probe11 import nodes
from statistics import mean
from pointwise import Fused

def build_x():
    return prepare11(build_model("P"),"X")
