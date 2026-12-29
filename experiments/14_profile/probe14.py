"""Profile A on a real fragment. Test exact FP32 reduction of the attention projections."""
from common14 import *
from probe13 import source
from attention12 import _rope3


def parts(layer,x,prog):
    w=layer.weight.t().contiguous()
    buf=x.new_empty((2,4,2,12,1024))
    prog.launch("components",(8,8,24),128,x,w,buf,1024,1024,512)
    a,b,c,d=buf.unbind(1)
    y=layer(x)
    report={}
    for name,u in [("tree",(a+b)+(c+d)),("other",(a+c)+(b+d)),("cross",(a+d)+(b+c)),("serial",((a+b)+c)+d)]:
        report[name]=[changed(y,(u[0]+u[1])+layer.bias),changed(y,(u[0]+layer.bias)+u[1])]
    return report


def rotate(fixed,qkv):
    qr=qkv.new_empty((2,16,12,64))
    kr=torch.empty_like(qr)
    v=qkv.new_empty((2,12,1024))
    _rope3[(96,)](qkv,fixed.cos,fixed.sin,qr,kr,v,enable_fp_fusion=False)
    return qr,kr,v.view(2,12,16,64).transpose(1,2)


def sdpa(q,k,v):
    return F.scaled_dot_product_attention(q,k,v,attn_mask=None,dropout_p=0.,is_causal=False)


def linear_input(y):
    return y.transpose(1,2).reshape(2,12,1024)
