"""Profiling and bitwise verification for the four-frame PatchEncoder."""
from pathlib import Path
from statistics import median
from contextlib import contextmanager
import sys

HERE23 = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE23.parent / "21_conv_prefetch"))
from fast21 import load21
from core21 import torch, graph, measure, checked, TESTS, real_examples, replay_check, write, compare
from lt12 import Plan, C, ptr, ref, size, lt, ok, info, workspace
from torch.nn.functional import linear


class Five(Plan):
    """FP32 cuBLASLt plan with five rows and an unchanged bias epilogue."""
    def __init__(self, k, m, work):
        super().__init__(k, m, work)
        for handle, rows in ((self.b, k), (self.c, m)):
            ok(lt.cublasLtMatrixLayoutDestroy(handle))
            ok(lt.cublasLtMatrixLayoutCreate(ref(handle), 0, C.c_uint64(rows),
                                              C.c_uint64(5), C.c_int64(rows)))

    def run(self, x, w, b, algo):
        assert (x.numel() == 5*self.k and w.shape == (self.m, self.k) and b.shape == (self.m,)
                and not torch.is_autocast_enabled("cuda")
                and all(v.dtype == torch.float32 and v.is_contiguous() and v.device == self.work.device
                        and v.data_ptr()%16 == 0 for v in (x,w,b)))
        y = x.new_empty((*x.shape[:-1], self.m))
        self.attr(8, ptr(b.data_ptr()))
        ok(lt.cublasLtMatmul(self.handle,self.desc,ref(self.alpha),ptr(w.data_ptr()),self.a,ptr(x.data_ptr()),self.b,
                            ref(self.beta),ptr(y.data_ptr()),self.c,ptr(y.data_ptr()),self.c,ref(algo),
                            ptr(self.work.data_ptr()),size(self.work.nbytes),ptr(torch.cuda.current_stream().cuda_stream)))
        return y


def groups(enc):
    bl = enc.blocks
    assert len(bl) == 8
    return dict(qkv=[(b.attn.to_q,b.attn.to_k,b.attn.to_v) for b in bl],
                out=[(b.attn.to_out[0],) for b in bl],
                up=[(b.mlp.ff[0][0],) for b in bl],
                down=[(b.mlp.ff[-1],) for b in bl])


def observe(enc, inp):
    rec = {}
    def save(mod, args, kw, y):
        rec[mod] = (args, kw, y)
    handles = [m.register_forward_hook(save, with_kwargs=True) for m in enc.modules()]
    try:
        compare(enc(inp[4]), inp[5])
    finally:
        for h in handles:
            h.remove()
    return rec


def profile(enc, rec):
    bl = enc.blocks
    subs = {key:[m for block in seq for m in block] for key,seq in groups(enc).items()}
    subs.update(blocks=list(bl), attention=[b.attn for b in bl], mlp=[b.mlp for b in bl],
                norm=[m for b in bl for m in (b.norm1,b.norm2)],
                activation=[b.mlp.ff[0][1] for b in bl], first=[enc.in_proj], last=[enc.out_proj])
    result = {}
    for key, seq in subs.items():
        if not all(m in rec for m in seq):
            continue
        call = lambda: [m(*rec[m][0],**rec[m][1]) for m in seq]
        ref_out = [rec[m][2] for m in seq]
        g, ys = graph(call)
        ts = measure(g, 18, 7)
        result[key] = dict(ms=median(ts), times=ts, count=len(seq),
                           weight_bytes=sum(p.nbytes for m in seq for p in m.parameters()),
                           **compare(ys, ref_out))
        print("patch", key, round(median(ts),6), flush=True)
    return result


def inputs(mods, rec):
    xs = [rec[m][0][0] for m in mods]
    assert all(x.data_ptr() == xs[0].data_ptr() and x.shape == xs[0].shape for x in xs)
    assert xs[0].numel()==5*mods[0].in_features
    return xs[0]


def weights(seq, transpose=False):
    def join(mods, attr):
        return getattr(mods[0],attr) if len(mods)==1 else torch.cat([getattr(m,attr) for m in mods])
    ws = [(join(mods,"weight"),join(mods,"bias")) for mods in seq]
    return [(w.T.contiguous().T,b) for w,b in ws] if transpose else ws


def errors(ys, refs):
    counts = []
    for a,b in zip(ys,refs,strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype == torch.float32
        counts.append((a.contiguous().view(torch.int32)!=b.contiguous().view(torch.int32)).sum())
    return int(torch.stack(counts).sum().item())


def implementation(spec, plan, bias):
    if spec["kind"] == "lt":
        algo = plan.algorithms(bias)[spec["rank"]]
        assert info(algo) == spec["algo"] and plan.compatible(algo,bias)
        return lambda x,w,b:plan.run(x,w,b,algo)
    assert spec["kind"] in ("linear","transpose")
    return linear


def sweep(seq, recs, work):
    # Time each shape across the eight distinct weight sets. Check every position of both voices.
    xs = [[inputs(ms,rec) for ms in seq] for rec in recs]
    refs = [[rec[m][2] for ms in seq for m in ms] for rec in recs]
    calls = [(m,x) for ms,x in zip(seq,xs[1]) for m in ms]
    base, out = graph(lambda:[m(x) for m,x in calls])
    compare(out,refs[1])
    result = dict(baseline=median(measure(base,15,7)), candidates=[], values=sum(y.numel() for row in refs for y in row))
    ws = weights(seq)
    w,b = ws[0]
    plan = Five(w.shape[1],w.shape[0],work)
    def run(row):
        return [part for x,(wi,bi) in zip(row,packed,strict=True)
                for part in op(x,wi,bi).chunk(len(seq[0]),-1)]
    try:
        specs = [dict(kind="transpose")]
        if len(seq[0])>1:
            specs.append(dict(kind="linear"))
        if all(x.is_contiguous() for row in xs for x in row):
            specs.extend(dict(kind="lt",rank=i,algo=info(a)) for i,a in enumerate(plan.algorithms(b))
                         if plan.compatible(a,b))
        for spec in specs:
            packed = weights(seq,True) if spec["kind"]=="transpose" else ws
            op = implementation(spec,plan,b)
            row = dict(spec=spec, first_errors=errors(run(xs[1]),refs[1]))
            result["candidates"].append(row)
            if row["first_errors"]:
                continue
            row["errors"] = sum(errors(run(x),y) for x,y in zip(xs,refs,strict=True))
            if row["errors"]:
                continue
            g,ys = graph(lambda:run(xs[1]))
            row["ms"] = median(measure(g,14,5))
            row["replay_errors"] = errors(ys,refs[1])
            del g,ys
    finally:
        plan.close()
    valid = [row for row in result["candidates"] if row.get("replay_errors")==0]
    result["valid"] = len(valid)
    if valid:
        best = min(valid,key=lambda r:r["ms"])
        result["best"] = best
        if best["ms"] < result["baseline"]*.99:
            result["chosen"] = best["spec"]
    return result


class Layer:
    """Temporary substitution only during 4-frame graph capture. Preserve native prompt handling."""
    def __init__(self, mods, wb, op):
        self.mods,self.wb,self.op = mods,wb,op
        self.old = [m.forward for m in mods]
        self.state = None

    def apply(self, i, x):
        if x.numel()!=5*self.wb[0].shape[1]:
            return self.old[i](x)
        if len(self.mods)==1:
            return self.op(x,*self.wb)
        if i==0:
            assert self.state is None
            self.state = (x, self.op(x,*self.wb).chunk(3,-1))
        assert self.state[0].data_ptr()==x.data_ptr()
        y = self.state[1][i]
        if i==2:
            self.state = None
        return y


@contextmanager
def capture_patch(enc, selection):
    """Enter before Runner20(...), exit after graph capture. Keep allocated weights on enc."""
    layers,plans = [],[]
    work = workspace()
    try:
        for key,spec in selection.items():
            seq = groups(enc)[key]
            ws = weights(seq,spec["kind"]=="transpose")
            w,b = ws[0]
            p = None
            if spec["kind"]=="lt":
                p = Five(w.shape[1],w.shape[0],work)
                plans.append(p)
            op = implementation(spec,p,b)
            for ms,wb in zip(seq,ws,strict=True):
                layer = Layer(ms,wb,op)
                layers.append(layer)
                for i,m in enumerate(ms):
                    m.forward = lambda x,i=i,layer=layer:layer.apply(i,x)
        yield (work,[layer.wb for layer in layers])
    finally:
        for layer in layers:
            for m,f in zip(layer.mods,layer.old):
                m.forward = f
        for p in plans:
            p.close()


def install_patch(model, selection):
    # Example: with install_patch(model, selection): runner=Runner20(model,"C")
    # The graph reads the packed weights and the scratch buffer on each replay.
    @contextmanager
    def scope():
        enc = model.tts_core.patch_encoder
        if hasattr(enc,"keep23"):
            raise ValueError("Already installed")
        with capture_patch(enc,selection) as state:
            enc.keep23 = state
            yield model
    return scope()


def validate(enc,samples,selection,control):
    x = samples[1][2][4].clone()
    with capture_patch(enc,selection) as state:
        g,y = graph(lambda:enc(x))
        counts = []
        for tag,idx,inp in samples:
            x.copy_(inp[4])
            g.replay()
            counts.append(dict(tag=tag,index=idx,errors=errors([y],[inp[5]]),values=y.numel()))
        result = dict(selection=selection,checks=counts,errors=sum(row["errors"] for row in counts))
        if not result["errors"]:
            ref,alt = [],[]
            x.copy_(samples[1][2][4])
            for i in range(12):
                pairs = [(control,ref),(g,alt)]
                for source,ts in pairs[::(-1 if i%2 else 1)]:
                    ts.extend(measure(source,12,1))
            compare(y,samples[1][2][5])
            result.update(reference=ref, alternative=alt, ref_ms=median(ref), ms=median(alt),
                          saved_ms=median(a-b for a,b in zip(ref,alt)))
        return result
