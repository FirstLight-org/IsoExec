"""Exercise the ordered local completion fold with independently replayed streams and changing expert IDs."""
import json

import torch

from isoexec.models.glm5_3_flash import bf16
from isoexec.models.glm5_3_flash.tests.bf16_post_down_mega_gpu import oracle
from isoexec.ops.moe.deepseek_v41_sm100 import mega
from isoexec.ops.moe.moe_sm100.sparse_slots import SlotProjections


@torch.inference_mode()
def main():
    dev=torch.device("cuda",0)
    g=torch.Generator(device=dev).manual_seed(918327)
    def rand(*shape):
        return torch.randn(*shape,device=dev,dtype=torch.bfloat16,generator=g).mul_(.037)
    hidden,inter,e,k=4096,2048,10,8
    gu,down=rand(e+1,2*inter,hidden),rand(e+1,hidden,inter)
    cases=[]
    for m,decl in ((1,199),(7,37)):
        schedule=mega.ExpertSchedule.post_down(hidden,inter,decl)
        direct=SlotProjections.bind(gu,down,k,schedule,limit=10.0)
        ref=bf16.Bf16CheckpointProjections(None,1,decl)
        ref.grouped=False
        fixtures=[]
        for _ in range(4):
            x=rand(m,hidden)
            ids=torch.randn(m,e,device=dev,generator=g).topk(k).indices.sort().values.int()
            scores=torch.randn(m,k,device=dev,generator=g)
            fixtures.append(((x,ids,scores),oracle(x,ids,scores,gu,down,ref)))
        inputs=[z.clone() for z in fixtures[0][0]]
        stream=torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(stream):
            direct.with_router(inputs[0], lambda _: (inputs[1],inputs[2]))
        stream.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            out=direct.with_router(inputs[0], lambda _: (inputs[1],inputs[2]))
        mismatch=torch.zeros((),device=dev,dtype=torch.int32)
        cases.append((stream,graph,inputs,out,fixtures,mismatch))
    torch.cuda.synchronize()
    for rnd in range(64):
        for i,(stream,graph,inputs,out,fixtures,mismatch) in enumerate(cases):
            with torch.cuda.stream(stream):
                src,want=fixtures[(rnd+i)%len(fixtures)]
                for dst,val in zip(inputs,src):
                    dst.copy_(val)
                graph.replay()
                mismatch.add_(torch.count_nonzero(out.view(torch.int16)!=want.view(torch.int16)))
    torch.cuda.synchronize()
    for stream,graph,inputs,out,fixtures,mismatch in cases:
        assert mismatch.item()==0, (len(out),mismatch.item())
        print(json.dumps(dict(rows=len(out),input_patterns=len(fixtures),replays=64,
                              concurrent_streams=len(cases),exact_bf16_words=64*out.numel())),flush=True)


if __name__=="__main__":
    main()
