"""Compare two exact local expert implementations on independently declared single-token BF16 layouts."""
import argparse
import json
import statistics

import torch

from isoexec.models.glm5_3_flash import bf16
from isoexec.models.glm5_3_flash.tests.bf16_post_down_mega_gpu import oracle
from isoexec.ops.moe.deepseek_v41_sm100 import mega
from isoexec.ops.moe.moe_sm100.sparse_slots import SlotProjections


GEOMETRIES = ((2048,1024,16,6,47),(4096,1024,32,4,211),(3072,1536,16,8,141),
              (512,256,8,2,37),(4096,2048,32,8,211))


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",type=int,choices=range(len(GEOMETRIES)),required=True)
    args=parser.parse_args()
    hidden,inter,e,top_k,decl=GEOMETRIES[args.case]
    dev=torch.device("cuda",0)
    gen=torch.Generator(device=dev).manual_seed(9417+args.case)
    def rand(*shape):
        return torch.randn(*shape,device=dev,dtype=torch.bfloat16,generator=gen).mul_(.04)
    gu,down=rand(e+1,2*inter,hidden),rand(e+1,hidden,inter)
    x=rand(1,hidden)
    ids=torch.arange(top_k,device=dev,dtype=torch.int32)[None,:]
    scores=torch.rand(1,top_k,device=dev,generator=gen)
    sched=mega.ExpertSchedule.post_down(hidden,inter,decl)
    direct=SlotProjections.bind(gu,down,top_k,sched,limit=10.0)
    ws=mega.Workspace.prepare(None,dev,e,top_k,hidden,inter,rows_per_rank=1)
    def baseline():
        return mega.experts(ws,x,ids,scores,gu,down,limit=10.,schedule=sched)
    funcs=dict(direct=lambda:direct.with_router(x,lambda _: (ids,scores)),persistent=baseline)
    model=bf16.Bf16CheckpointProjections(None,1,decl)
    model.grouped=False
    inputs=[]
    for _ in range(2):
        routes=torch.randperm(e,device=dev,generator=gen)[:top_k].sort().values.int()[None,:]
        vals=torch.randn(1,top_k,device=dev,generator=gen)
        img=rand(1,hidden)
        inputs.append((img,routes,vals,oracle(img,routes,vals,gu,down,model)))
    graphs={}
    for name,fn in funcs.items():
        fn()
        torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output=fn()
        for image,route,val,y in inputs:
            x.copy_(image);ids.copy_(route);scores.copy_(val)
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(output.view(torch.int16),y.view(torch.int16),rtol=0,atol=0)
        graphs[name]=(graph,output)
    samples={key:[] for key in graphs}
    keys=list(graphs)
    for rnd in range(9):
        image,route,val,_=inputs[rnd%2]
        x.copy_(image);ids.copy_(route);scores.copy_(val)
        for key in keys[rnd%2:]+keys[:rnd%2]:
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            graph=graphs[key][0]
            graph.replay();start.record()
            for _ in range(9):
                graph.replay()
            end.record();end.synchronize()
            samples[key].append(start.elapsed_time(end)*1000/9)
    print(json.dumps(dict(kind="bf16_local_single_token_generalization",hidden=hidden,intermediate=inter,
                          experts=e,top_k=top_k,declaration=decl,gate_segments=sched.gate_segments,
                          raw_device_us=samples,median_us={k:statistics.median(v) for k,v in samples.items()},
                          fills_wave=direct.fills_projection_wave(hidden,inter,top_k,sched,torch.cuda.get_device_properties(dev).multi_processor_count),
                          exact_words=4*hidden,device=str(torch.cuda.get_device_properties(dev).uuid))),flush=True)


if __name__=="__main__":
    main()
