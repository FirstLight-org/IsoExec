# glm_kpool_sm100 — GLM-5.3-Flash pooled sparse attention on Blackwell (SM100a)

The learned key-pooling **selector** (no gradient) and the **attention** over the lists it emits. One numerical
program per region: engine prefill, chunked prefill, decode and the trainer's full sequence all run the absorbed
(ABS) expression on `sparse_sm100`'s dual-rail leaf. There is no projected-key (NONABS) program, no per-token
program tag and no tag cache.

| recipe (impl id) | op | files |
|---|---|---|
| `sm100_glm_kpool_select_v2` | `attention.dsa.glm_kpool_nope.select` | `csrc/selector.cu`, `ops.py` |
| `sm100_glm_kpool_abs_v3` (bf16 latent), `sm100_glm_kpool_abs_fp8_v3` (V4.1 FP8 latent records) | `attention.dsa.glm_kpool_nope.attn_abs` | `csrc/absorb.cu`, `csrc/absorb_tc.cuh`, `absorbed.py`, `sparse_sm100/dualrail.py` |

Build: `_extension.extension("selector" | "abs")` under the shared SM100 profile (`--ftz=false --fmad=false`); both are
in `ops/prebuilt.py::EXTENSIONS` (`glm_kpool_selector`, `glm_kpool_abs`).

## 1. Schedule (policy 7.4, `schedule.py`)

Every segment count and length is `isoexec.ops.schedule_policy` applied to the model shape, with no hardware
specification registered (one segment per shard for every rule-3 reduction):

| reduction | what | rule | n | S | G | merge | lanes |
|---|---|---|---:|---:|---:|---|---:|
| `pz` | pool softmax normaliser over the P slots | 3 | 4 | 4 | 1 | – | 1 |
| `pk` | pooled key over the P slots | 3 | 4 | 4 | 1 | – | 1 |
| `idot` | index dot over 128 dims, K16 steps from +0 | 3 | 128 | 128 | 1 | – | 1 |
| `iscore` | sum over the 32 index heads | 3 | 32 | 32 | 1 | – | 8 |
| `qa` | `q W_k` over 256 dims, K16 steps from +0 | 3 | 256 | 256 | 1 | – | 1 |
| `sc` | `q_abs . latent` over 512 dims | 3 | 512 | 512 | 1 | – | 2 |
| `ol` | softmax-weighted latent sum over the member list | 1 | 2051 | 64 | all | continued chain | 1 |
| `O` | `o_lat W_v` over 512 dims, K16 steps from +0 | 3 | 512 | 512 | 1 | – | 1 |
| `sel` | top-k by (key, pool index) | exact, no schedule | | | | | |

List capacity: `reduce(2051, b=64).S = 2112` (33 blocks). `schedule.digest()` hashes the generated schedule with the
recipe ids. Difference from the previous port: `iscore` was two segments of 16 heads (8 lanes each, then
`half0 + half1`); it is now one segment of 32 heads on 8 lanes. `ol` ran the projected program's 64-key windows in
key coordinates for prefill rows; that program is gone.

## 2. Selector

Inputs: `q` [B,Tq,32,128] bf16, `k` (after the indexer LayerNorm) and gate logits [B,Tk,128] bf16, `ape` [P,128],
raw head weights [B,Tq,32], key mask (contiguous span; left / right padding). Query `i` sits at key position
`Tk - Tq + i` (prefill Tq = Tk, a chunk Tq < Tk, decode Tq = 1).

1. **Pool** per (row, complete pool, channel): `l = fp32(gate) + fp32(ape)`; `m = max_s l`; `e = expf(l - m)`; sum =
   left fold from +0; `p = bf16(e / sum)`; `prod = bf16(p * k)`; pooled key = `bf16(left fold of prod from +0)`.
2. **Score** per (query, visible complete pool): `dot_h` = 8 ascending `mma.sync.m16n8k16` steps from zero;
   `v_h = (fp32(w_h) * fp32(32**-0.5)) * relu(dot_h * fp32(128**-0.5))`; lane `l` = chain from +0 over heads
   `l, l+8, l+16, l+24`; the 8 lanes by the adjacent tree; `+ 0`.
3. **Top-k** per query: score descending (+0 == -0, NaN highest), then pool index ascending; radix select with
   warp-private histograms, ordered compaction, bitonic sort; no atomics.
4. **Table** int32 [B,Tq,2051]: slots `[0, 2048)` the selected pools in rank order (P ascending tokens each), slots
   `[2048, 2051)` the incomplete causal tail, `-1` elsewhere. **Lists** int32 [B,Tq,2112]: the same members
   ascending as latent cache rows (`b * stride + position`, or paged rows through a block table), `-1` padded.

Incremental pooled cache: `ops.pool_update` / `engine.update_pools` fill pools `[pool_from, count // P)` in place with
the same per-pool program.

## 3. Attention (`absorbed.py`)

With `W = kv_b_proj.weight` [H*512, 512] (head h: 256 rows `W_k`, then 256 rows `W_v`; a TP rank holds its heads'
rows) and the latent `c` (bf16 [S,512] or 528-byte FP8 records):

1. `q_abs = bf16(W_k^T q)`: per element `+0` then 16 ascending K16 steps (tcgen05 or mma.sync, identical bytes).
2. `o_lat, lse = dualrail_attn(q_abs, c, list, 1/16)`: `sm100_sparse_dualrail_v1`, 33 blocks of 64 list positions,
   one continued chain. `launch_width(max_members)` cuts a launch to the blocks its rows can occupy (execution only).
3. `out = bf16(W_v o_lat)`: 32 ascending K16 steps from `+0`.

Backward: `sparse_sm100.bwd.sparse_attn_bwd` for `(dq_abs, dc)`, head GEMMs for `dq` and `do_lat`, `wgrad` (rows in
ascending chunks of 64, one chain per element) for `dW_k`, `dW_v`. No atomics; repeat runs are bit-identical. The
FP8 variant quantizes per token in the forward and passes `dlatent` straight through.

## 4. Engine (`engine.py`)

`PagedCache`: latent (bf16 [blocks,64,512] or FP8 [blocks,64,528]), indexer key and gate (bf16 [blocks,64,128]) and
pooled keys (bf16 [blocks,16,128]) behind one block table per request, `PAGE = 64`. `engine.step` serves any mix of
prefill-chunk and decode rows: append -> complete pools -> select -> attend; device tensors only, CUDA-graph
capturable.

## 5. Evidence (`tests/`, B200)

Compared values / mismatches (`ISOEXEC_GLM_BATTERY_DIR` collects the counts):

* `test_selector_gpu.py` (35 tests): 26,958,349 / 0. Pool vs float64 and vs the recipe emulation; score vs float64;
  **score kernel == CPU interpreter of the generated schedule** (580 scores, incl. a probe that separates it from the
  old two-segment sum); top-k vs the declared order; ties, NaN; execution configs; repeat; batch invariance, left /
  right padding; decode == prefill; chunked prefill == prefill; CUDA-graph decode; incremental pooled cache == full;
  fused lists == sorted members with pools dropped (T = 2700).
* `test_absorbed_gpu.py` (14 tests): 1.75e9 / 0. **Trainer full sequence == engine prefill == chunks of 1000 / 333 /
  64 / (7, 515) == token-by-token decode == prefill 2100 + decode**, every position and head of T = 2200 with left
  padding, shuffled pages, bf16 and FP8 latent (72,089,600 values per mode); batch composition (permutation, lone
  rows, a request alone); TP ranks of 32 / 16 / 8 heads == the 64-head run; a captured decode step replayed for 100
  tokens; head GEMM tcgen05 == mma.sync at every column tile; FP8 leaf == bf16 leaf on the dequantization; launch
  width; **kernels == CPU interpreter of the generated schedule stage by stage** (`q_abs`, `o_lat`, `out`; 51,200
  values, device `exp2f` / division, the fitted tensor-core step model).
* `test_absorbed_bwd_gpu.py` (7 tests): gradients vs float64 autograd within 2e-2 relative (H = 64 / 32 / 8, a
  2051-member list); exact zeros for unselected keys and padded queries; repeat x3 bitwise (bf16, FP8); FP8 backward
  == bf16 backward on the dequantization.

## 6. Not claimed

* Output bits differ from the previous port (index-head sum; one attention program).
* The FP8 latent records use FL's V4.1 window-record quantizer; native vLLM 0.33 stores a plain FP8 cache for
  GLM-5.3 on SM100, a different quantization.
* Native vLLM's indexer cache holds FWHT-rotated FP8 pooled keys (`index_kpool_compress`); this selector scores bf16
  pooled keys, as the region declares.
