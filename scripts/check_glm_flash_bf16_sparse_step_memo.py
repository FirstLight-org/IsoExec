"""Two sparse layers of one engine step sharing the step's derived index tensors (memo) publish the same outputs and
cache bytes as layers that derive them per call, through chunked prefill and decode."""
import json, sys
from pathlib import Path
import torch
from isoexec.models.glm5_3_flash import config as gcfg
from isoexec.models.glm5_3_flash.attention import GlmSparseAttention, SparseAttentionWeights
from isoexec.models.glm5_3_flash.seams import Bf16MasterProjections

CK = Path("/tmp/akj2-glm53-rollout-20261201/GLM-5.3-Flash-BF16-L4")


def main():
    geom = gcfg.geometry(json.loads((CK / "config.json").read_text()))
    w = SparseAttentionWeights.from_checkpoint(CK, 3)
    att = GlmSparseAttention(geom, w, Bf16MasterProjections())
    b, t = 5, 150
    g = torch.Generator().manual_seed(7)
    x = torch.randn(b, t, 4096, generator=g)
    x = (x / x.square().mean(-1, keepdim=True).sqrt()).to("cuda", torch.bfloat16)
    nblk = (t + 63) // 64
    bt = torch.randperm(b * nblk, generator=torch.Generator().manual_seed(3)).to("cuda", torch.int32).view(nblk, b).t().contiguous()
    caches = [att.allocate(b * nblk) for _ in range(4)]
    counts = [150, 97, 64, 1, 130]
    done = torch.zeros(b, dtype=torch.long, device="cuda")
    chunks = [40, 23, 1, 1, 1, 64, 1]
    ci, words, diffs = 0, 0, 0
    with torch.no_grad():
        while any(int(done[r]) < counts[r] for r in range(b)):
            n = chunks[min(ci, len(chunks) - 1)]; ci += 1
            live = [r for r in range(b) if int(done[r]) < counts[r]]
            req = torch.cat([torch.full((min(n, counts[r] - int(done[r])),), r, device="cuda") for r in live])
            pos = torch.cat([torch.arange(int(done[r]), int(done[r]) + min(n, counts[r] - int(done[r])), device="cuda") for r in live])
            xs = x[req, pos].contiguous()
            pool_from = (done // 4).int()
            ref = [att.engine_step(caches[i], bt, req, pos, xs, pool_from) for i in (0, 1)]
            memo = {}
            got = [att.engine_step(caches[i], bt, req, pos, xs, pool_from, memo=memo) for i in (2, 3)]
            assert "glm_kpool.step_rows" in memo
            for a, c in zip(ref, got):
                diffs += int((a.view(torch.int16) != c.view(torch.int16)).sum()); words += a.numel()
            done.scatter_reduce_(0, req, pos + 1, reduce="amax")
        torch.cuda.synchronize()
        for i, j in ((0, 2), (1, 3)):
            for name in vars(caches[i]):
                ta, tb = getattr(caches[i], name), getattr(caches[j], name)
                if isinstance(ta, torch.Tensor):
                    diffs += int((ta.contiguous().view(torch.uint8) != tb.contiguous().view(torch.uint8)).sum())
                    words += ta.numel()
    print(f"sparse memo check: {diffs} differing words of {words} (outputs + all cache bytes), {ci} calls")
    sys.exit(1 if diffs else 0)


if __name__ == "__main__":
    main()
