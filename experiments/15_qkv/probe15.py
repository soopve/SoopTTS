"""Recover real B inputs and baseline kernel counts before projection replacement."""
from common15 import *
from probe11 import nodes


def example(m):
    r=make14(m,"B",shared=True)
    inp=real_examples(r,TESTS[:1])[1][2]
    xt,pair=inputs_for_patch(*inp[:4])
    q=QKV(r.core)
    saved=[]
    orig=q.project
    def save(a,x):
        saved.append((a,x))
        return orig(a,x)
    q.project=save
    r.fast14.predict(r.fixed,q,r.fast13,pair,0)
    q.project=orig
    assert len(saved)==11
    return r,q,saved


def diffs(left,right):
    return [changed(l,r) for a,b in zip(left,right,strict=True) for l,r in zip(a,b,strict=True)]
