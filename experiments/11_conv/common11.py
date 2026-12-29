"""Compact model and helpers for the convolution tests."""
from pathlib import Path
import sys
HERE11=Path(__file__).resolve().parent
PREV=HERE11.parent/"08_dit"
sys.path.insert(0,str(PREV))
from lab import (torch, GraphBase, F, capture, check, digest, checked, write, ROOT, TESTS, REF, ORIG,
                 audio, sha, mem, graph, measure, changed, median, sync_time, grid, count_nodes)
from candidate import build_model, VOICES, TARGET, FILE, PKG, read
from pointwise import affine


def inputs_for_patch(hist,backbone,speaker,noise):
    x=torch.cat([hist,noise],1)
    cond=torch.cat([backbone.repeat_interleave(4,dim=1),speaker.unsqueeze(1).repeat(1,12,1)],dim=-1)
    return x,torch.cat([torch.cat([x,cond],2),torch.cat([x,cond*0],2)],0)


def real_examples(runner,cases=TESTS[:2]):
    """Retain input, fresh noise and expected graph output from start/middle/end of speech."""
    orig=runner._flow
    store=capture(runner.model)
    examples=[]
    run=[]
    def save(*a,**kw):
        z=orig(*a,**kw)
        run.append(tuple(v.clone() for v in (*runner.inputs,runner.noise,runner.output,runner.embedding)))
        return z
    runner._flow=save
    try:
        for tag,v,text in cases:
            run.clear()
            y,sr=runner.speak(v,text)
            check(tag,y,store)
            for i in [0,len(run)//2,len(run)-1]:
                examples.append((tag,i,run[i]))
    finally:
        runner._flow=orig
    return examples


def replay_check(runner,examples):
    for name,idx,inputs in examples:
        for buf,value in zip((*runner.inputs,runner.noise),inputs[:4],strict=True):
            buf.copy_(value)
        runner.graph.replay()
        assert changed(runner.output,inputs[4])==0,(name,idx,"output")
        assert changed(runner.embedding,inputs[5])==0,(name,idx,"patch_encoder")


def nchw(x):
    return x.transpose(1,2).unsqueeze(2).contiguous(memory_format=torch.channels_last)

def ntc(y):
    return y.squeeze(2).transpose(1,2)

def conv(x,w,b):
    return ntc(F.conv2d(nchw(x),w,b,padding=(0,1)))

def nhwc(w):
    return w.permute(0,2,3,1).view(1024,3,1024)
