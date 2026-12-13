# Submission

## Track

- Track: `opt-gpt-oss`
- Model: `openai/gpt-oss-20b`
- Category: `other`
- Best-use tracks: none
- Team lead: `@JasonKrijgsman`
- Branch of the public fork that holds the final code: `opt-gptoss-mxfp4-decode`

## What changed and why

Halo's lazy loader decoded `openai/gpt-oss-20b` MXFP4 expert weights through `transformers` `convert_moe_packed_tensors`.
That path expanded packed `uint8` nibbles into `int64` and `float32` intermediates before casting and transposing into `[E, K, R]`.
We updated `Mxfp4Decode` in `halo/model_loading/lazy_safetensors/conversion.py` to build a fixed, input-independent `[256, 256, 2]` `bfloat16` lookup table over the 256-entry E8M0 scale domain and 256 packed-byte domain.
This finite-domain mathematical mapping covers all 65,536 `(e8m0_scale, packed_byte)` pairs of the MXFP4 format once at import without reading or caching any checkpoint weights or benchmark outputs.
On GPU tensors, `Mxfp4Decode.combine` gathers `bfloat16` pairs directly without `float32` buffers; on CPU tensors, an auto-compiled OpenMP C++ kernel decodes and transposes 32x32 tiles inside L1 cache.

## Result

Halo 1.3.0 defines no reference row for checkpoint weight loading (`README.md` places weight loading on any model outside the reference rows), so we enter `category: other`.
We measured `base_commit` and `opt-gptoss-mxfp4-decode` inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on one `B200` node with `OMP_NUM_THREADS=16`.
The benchmark isolates `load_ep_model_lazy` Safetensors shard reading and MXFP4 dequantization by replacing `apply_ep_layers` with an identity pass identically on both `base_commit` and `opt-gptoss-mxfp4-decode`, allowing single-GPU measurement of `EP=1`, `EP=2`, and `EP=8` rank shards without multi-GPU DeepEP group setup.
Each point used one discarded warm-up launch and 3 cold interleaved process repeats on local NVMe shards of `openai/gpt-oss-20b` at revision `6cee5e81ee83917806bbde320786a8fb61efebee`.

- Isolated `load_ep_model_lazy EP=1` on `35.60 GiB` expert BF16: `8.9283` GiB/s in `3.9869` s on base vs `9.9058` GiB/s in `3.5934` s on head (`1.1095x`, `+10.95%`).
- Isolated `load_ep_model_lazy EP=2` rank shard on `17.80 GiB` expert BF16: `5.9029` GiB/s in `3.0151` s on base vs `6.5710` GiB/s in `2.7085` s on head (`1.1132x`, `+11.32%`).
- Isolated `load_ep_model_lazy EP=8` rank shard on `4.45 GiB` expert BF16: `2.2944` GiB/s in `1.9392` s on base vs `2.2721` GiB/s in `1.9583` s on head (`0.9903x`).
- Isolated `CPU Mxfp4Decode.combine` across `8` projections and `5.93 GiB` BF16: `0.1468` GiB/s in `40.4134` s on base vs `1.2241` GiB/s in `4.8465` s on head (`8.3386x`).
- Checksums matched bit for bit across all repeats, with `ffffffffe274f380` on `load_ep_model_lazy` and `fffffffffd218ec0` on `Mxfp4Decode.combine`.

## How to reproduce

```bash
OMP_NUM_THREADS=16 python -c "import json, os, time, torch; from huggingface_hub import snapshot_download; from transformers import AutoConfig, GptOssForCausalLM; import halo.model_loading.parallel.ep as ep_mod; from halo.distributed.expert_parallel.config import EPConfig; from halo.model_loading.lazy_safetensors.conversion import MXFP4_PROJECTIONS; from halo.model_loading.parallel.ep import load_ep_model_lazy; ep_size = int(os.environ.get('BENCH_EP_SIZE', '1')); ep_mod.apply_ep_layers = lambda model, *a, **k: model; snap = snapshot_download('openai/gpt-oss-20b', revision='6cee5e81ee83917806bbde320786a8fb61efebee', token=False); cfg = AutoConfig.from_pretrained(snap); ep_cfg = EPConfig(ep_size=ep_size, stage_world_size=ep_size, nvlink_domain_size=ep_size, experts_fsdp_managed=(ep_size==1), fp32_experts=False); t0 = time.perf_counter(); m = load_ep_model_lazy(snap, ep_cfg, cfg, dtype=torch.bfloat16, trust_remote_code=False, model_class=GptOssForCausalLM); dt = time.perf_counter() - t0; sd = m.state_dict(); eb = sum(v.numel() * v.element_size() for k, v in sd.items() if k.rpartition('.')[2] in MXFP4_PROJECTIONS); gib = eb / (1024.0 ** 3); print(json.dumps({'ep_size': ep_size, 'load_seconds': round(dt, 4), 'decoded_expert_bf16_gib': round(gib, 4), 'decoded_gib_per_s': round(gib / dt, 4)}))"
```

This single-process command uses only symbols present on `base_commit` and runs identically on `base_commit` and `opt-gptoss-mxfp4-decode` on one `B200` GPU.
From a cold cache including the 13 GB model download it finishes in about 6 minutes, or under 2 minutes once cached; the multi-repeat interleaved harness and checksum logs sit in `competition/benchmarks/bench_gptoss_mxfp4_load.py` and `competition/artifacts/gpt_oss_20b_mxfp4_lazy_load/`.

## Platforms used

- Halo 1.3.0: `halo/model_loading/lazy_safetensors/conversion.py` and `load_ep_model_lazy` inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
- Modal: `1x NVIDIA B200` node with 32 vCPUs (`OMP_NUM_THREADS=16`) for the cold interleaved lazy-load and CPU `Mxfp4Decode.combine` benchmarks (`9.21` B200 GPU-minutes for the final benchmark job; `32.09` B200 GPU-minutes across all development and timeout-probe runs).
- Hugging Face Hub: MXFP4 Safetensors shards of `openai/gpt-oss-20b` at `6cee5e81ee83917806bbde320786a8fb61efebee` and writeup Space.

## What it builds on

Nothing outside Halo 1.3.0, PyTorch, `transformers`, and the system `g++` OpenMP compiler in the image.

## Limits

The benchmark isolates `load_ep_model_lazy` shard decoding with `apply_ep_layers` bypassed on both sides, so it does not time post-load distributed DeepEP layer wrapping or training-to-serving weight synchronization.
At `EP=8`, each rank decodes only `4.45 GiB` of expert weights, so fixed non-expert initialization of about `1.85` s dominates wall time (`0.9903x`); if `g++` is absent on CPU, `Mxfp4Decode.combine` falls back to the PyTorch pair-LUT gather.

## Acknowledgment

- Rules read and accepted by: `@JasonKrijgsman`, 2026-12-06
