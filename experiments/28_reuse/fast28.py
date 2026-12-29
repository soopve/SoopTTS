"""Build the Live convolution graph with shared weights during initialization."""
import sys
from pathlib import Path
from unittest.mock import patch
DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(DIR.parent/"24_norm"))
from fast24 import load24
import fast21,compact21
from stream28 import Wrap

def load28():
    if not __debug__ or fast21.CFG!=("half",16,64,64,4,4,10):
        raise ValueError("Convolution weight reuse requires the validated layout and enabled assertions")
    # Run during single-threaded initialization only. Restored immediately after capture.
    with patch.object(compact21,"_stream",Wrap((True,""))):
        return load24("A")
