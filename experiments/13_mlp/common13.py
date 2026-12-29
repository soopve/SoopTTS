"""Reference implementation for MLP checks on the RTX 3090."""
from pathlib import Path
import sys
HERE13=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE13.parent/"12_profile"))
from candidate12 import *


def mat_cfg(k):
    if k==1024:return 3072,3,342
    if k==3072:return 1024,10,308
    raise ValueError(k)
