"""Preserve the reference KV cache and output projection."""
from pathlib import Path
import sys
HERE15=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE15.parent/"14_profile"))
from fast14 import *
from lt12 import qkv_params
