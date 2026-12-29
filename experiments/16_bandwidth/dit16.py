"""Measure a complete ten-step DiT trajectory using CUDA events and graph replay.
Useful bytes count each distinct parameter once per invocation, never DRAM counters.
Rows are isolated graphs, not additive timings. Layer runs each cover ten time steps.
"""
from pathlib import Path
import sys
from statistics import median
from types import SimpleNamespace

HERE16 = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE16.parent / "15_qkv"))
from fast15 import (torch, build_x, make15, group15, projection, linear_input, sdpa, affine,
                    real_examples, replay_check, inputs_for_patch, TESTS, checked, digest, write,
                    graph, measure, changed)


def flatten(x):
    if isinstance(x, torch.Tensor):
        yield x
    else:
        for v in x:
            yield from flatten(v)


def payload(*values):
    return sum(x.nbytes for x in flatten(values))


def compare(out, ref):
    counts = []
    n = 0
    for a, b in zip(flatten(out), flatten(ref), strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype == torch.float32
        counts.append((a.contiguous().view(torch.int32) != b.contiguous().view(torch.int32)).sum())
        n += a.numel()
    bad = int(torch.stack(counts).sum().item())
    assert bad == 0, bad
    return dict(values=n, errors=bad)


def cost(weight_bytes, activation_bytes, flops, packed_bytes=None):
    return dict(weight_bytes=weight_bytes, packed_bytes=weight_bytes if packed_bytes is None else packed_bytes,
                activation_bytes=activation_bytes, flops=flops)


def add(costs):
    costs = list(costs)
    return {k:sum(r[k] for r in costs) for k in ("weight_bytes", "packed_bytes", "activation_bytes", "flops")}


def result(name, meta, elapsed, same):
    ms = median(elapsed)
    row = dict(**meta, **same, times_ms=elapsed, ms=ms, weight_gbs=meta["weight_bytes"]/ms/1e6,
               packed_gbs=meta["packed_bytes"]/ms/1e6, tflops=meta["flops"]/ms/1e9)
    print(name, round(ms, 6), "ms", round(row["weight_gbs"], 2), "useful GB/s", same["errors"], "errors")
    return row


def bench(name, call, expected, meta, n=6):
    g, out = graph(call)
    compare(out, expected)
    times = measure(g, n, 9)
    return result(name, meta, times, compare(out, expected))


def project(r, h):
    return projection(r.group, r.fx, r.b.attn, h, r.ma, r.sa)


def out_proj(r, y):
    return r.layer.run(linear_input(y), r.ga, r.x)


def convolution(r, h, residual):
    u = r.b.conv(affine(h, r.mc, r.sc), mask=None)
    return affine(u, r.gc, residual, True)


def block(r):
    x = out_proj(r, sdpa(*project(r, r.b.norm1(r.x))))
    z = convolution(r, r.b.norm2(x), x)
    return r.ff.run(r.b.norm3(z), r.mm, r.sm, r.gm, z)


def get_stages(r):
    b = r.b
    r.h = b.norm1(r.x)
    r.qkv = project(r, r.h)
    r.y = sdpa(*r.qkv)
    r.a = out_proj(r, r.y)
    r.n2 = b.norm2(r.a)
    r.z = convolution(r, r.n2, r.a)
    r.n3 = b.norm3(r.z)
    r.o = r.ff.run(r.n3, r.mm, r.sm, r.gm, r.z)
    # Logical sizes include the zero padding in packed MLP tiles.
    ff = r.ff
    norms = sum(p.nbytes for m in (b.norm1,b.norm2,b.norm3) for p in m.parameters())
    weights = r.group.fused[b.attn]
    assert len(weights) == 2 and weights[0].numel() == 1024*3072
    assert r.h.shape == (2,12,1024) and r.qkv[0].shape == (2,16,12,64)
    r.meta = {
        "qkv":cost(payload(weights), payload(r.h,r.qkv,r.ma,r.sa,r.fx.cos,r.fx.sin), 2*24*1024*3072),
        "sdpa":cost(0, payload(r.qkv,r.y), 4*2*16*12*12*64),
        "out":cost(payload(r.layer.w,r.layer.b), payload(r.y,r.x,r.ga,r.a), 2*24*1024*1024),
        "conv":cost(payload(b.conv.w1,b.conv.b1,b.conv.w2,b.conv.b2), payload(r.n2,r.mc,r.sc,r.gc,r.a,r.z),
                    2*24*2*3*1024*1024),
        "mlp":cost(4*(2*1024*3072+3072+1024), payload(r.n3,r.mm,r.sm,r.gm,r.z,r.o),
                   2*24*2*1024*3072, payload(ff.w1,ff.w2,ff.b1,ff.b2)),
        "norms":cost(norms, payload(r.x,r.h,r.a,r.n2,r.z,r.n3), 0)
    }
    r.total = add(r.meta.values())
    r.total["activation_bytes"] = payload(r.x,r.sa,r.ma,r.ga,r.sm,r.mm,r.gm,r.sc,r.mc,r.gc,r.fx.cos,r.fx.sin,r.o)


def final(d, x, gain, shift):
    last = d.final_layer
    return last.linear(affine(last.norm_final(x), gain, shift))


def trajectory(runner, group, inp):
    fx = runner.fixed
    d = fx.dit
    xt, pair = inputs_for_patch(*inp[:4])
    rows, io = [], []
    for step, (blocks,shift,gain) in enumerate(fx.params):
        # GraphBase updates pair in place, retain an immutable snapshot for each step.
        pair_in = pair.clone()
        x = first = d.in_proj(pair_in)
        for j, (layer, ff, b, p) in enumerate(zip(runner.fast14.layers, runner.fast13.layers,
                                                  d.blocks, blocks, strict=True)):
            r = SimpleNamespace(step=step, index=j, layer=layer, ff=ff, b=b, fx=fx, group=group, x=x)
            r.sa,r.ma,r.ga,r.sm,r.mm,r.gm,r.sc,r.mc,r.gc = p
            get_stages(r)
            rows.append(r)
            x = r.o
        pred = final(d, x, gain, shift)
        io.append((pair_in, first, x, gain, shift, pred))
        pos, neg = pred.chunk(2)
        xt[:,8:] = xt[:,8:] + fx.deltas[step].view(-1,1,1)*(3.*pos[:,8:] - 2.*neg[:,8:])
        if step != 9:
            pair[:,8:,:64].copy_(xt[:,8:])
    assert len(rows)==110 and len(io)==10
    assert changed(xt[:,8:], inp[4])==0 and changed(runner.encoder(xt[:,8:]), inp[5])==0
    return rows, io


def encoder_cost(runner, inp):
    # Count actual Linear invocations, not every module in a checkpoint.
    enc = runner.core.patch_encoder
    ops = []
    def hook(name):
        def observe(m, args, y):
            tokens = y.numel()//m.out_features
            ops.append(dict(name=name, tokens=tokens, shape=list(m.weight.shape),
                            weight_bytes=sum(p.nbytes for p in m.parameters()),
                            flops=2*tokens*m.weight.numel()))
        return observe
    handles = [m.register_forward_hook(hook(name)) for name,m in enc.named_modules()
               if isinstance(m, torch.nn.Linear)]
    try:
        y = runner.encoder(inp[4])
        assert changed(y,inp[5])==0
    finally:
        for h in handles:
            h.remove()
    # Include norms, learned tokens etc. once. FLOPs exclude pointwise work.
    assert ops
    nbytes = sum(p.nbytes for p in enc.parameters())
    sdpa_flops = sum(4*r["tokens"]**2*r["shape"][0] for r in ops if r["name"].endswith("attn.to_q"))
    return cost(nbytes, payload(inp[4],inp[5]), sum(r["flops"] for r in ops)+sdpa_flops), ops
