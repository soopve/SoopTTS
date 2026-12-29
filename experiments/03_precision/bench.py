"""One measured C or D block per process, matching against the original model from 01."""
from mixed import *
import numpy as np,soundfile as sf,subprocess,gc

def mem():
    torch.cuda.synchronize()
    data=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
    driver=next(int(r.split(',')[1]) for r in data.splitlines() if r.split(',')[0].strip()==str(os.getpid()))
    return dict(allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved(),driver_mib=driver)

def digest(x):
    return hashlib.sha256(x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
