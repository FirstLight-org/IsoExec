"""First capture after prepare and persistent graph replay after replacement of named expert/router weights."""
import json

import torch

from isoexec.models.glm5_3_flash import bf16, seams


@torch.inference_mode()
def main():
    device = torch.device("cuda", 0)
    count, hidden, intermediate, top_k = 32, 4096, 2048, 8
    generator = torch.Generator(device=device).manual_seed(59745)

    def tensor(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16, generator=generator).mul_(.03)

    def projections():
        return seams.MlpWeights(*(seams.ProjWeight(tensor(*dims)) for dims in
                                  ((intermediate, hidden), (intermediate, hidden), (hidden, intermediate))))

    for declaration in (37, 211):
        engine = bf16.Bf16CheckpointProjections(None, 1, declaration)
        reference = bf16.Bf16CheckpointProjections(None, 1, declaration)
        reference.grouped = False
        rows = tensor(1, hidden)
        bias = torch.zeros(count, device=device)
        bias[:top_k] = 2.
        w = seams.MoeWeights(tensor(count, hidden), bias, [projections() for _ in range(count + 1)], top_k)
        engine.prepare_engine_experts(w, None, None, 19)
        binding = engine.persistent
        assert binding is not None and binding.slots is not None
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = engine.moe(rows, w)

        def check():
            graph.replay()
            want = reference.moe(rows, w)
            torch.cuda.synchronize(device)
            torch.testing.assert_close(output.view(torch.int16), want.view(torch.int16), rtol=0, atol=0)
            assert torch.isfinite(output).all()

        check()
        first = output.clone()
        pointers = (binding.gate_up.data_ptr(), binding.down.data_ptr(), binding.router.data_ptr(), binding.bias.data_ptr())
        w.router = -w.router
        w.bias = w.bias.flip(0)
        w.experts[-1].down.master = tensor(hidden, intermediate)
        w.experts[-2].gate.master = tensor(intermediate, hidden)
        w.experts[-2].up.master.neg_()
        engine.prepare_engine_experts(w, None, None, 19)
        assert engine.persistent is binding
        assert pointers == (binding.gate_up.data_ptr(), binding.down.data_ptr(), binding.router.data_ptr(), binding.bias.data_ptr())
        check()
        assert not torch.equal(first.view(torch.int16), output.view(torch.int16))
        for _ in range(3):
            rows.copy_(tensor(*rows.shape))
            check()
        pooled = tensor(3, hidden)
        result = engine.moe(pooled, w)
        torch.testing.assert_close(result.view(torch.int16), reference.moe(pooled, w).view(torch.int16), rtol=0, atol=0)
        assert engine.moe(pooled[:0], w).shape == (0, hidden)
        print(json.dumps(dict(declaration=declaration, gate_segments=binding.schedule.gate_segments,
                              captured_before_first_user_call=True, replaced_parameters=4,
                              before_after_graph_checks=5, pooled_fallback_rows=3)), flush=True)
        del graph, output, engine, binding, w


if __name__ == "__main__":
    main()
