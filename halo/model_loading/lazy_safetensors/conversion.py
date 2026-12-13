"""The closed hub-conversion op vocabulary and a checkpoint key plan translated into it for the lazy loaders. Each op
acts on one declared dim, so the expert planner keeps its ranged reads; an entry using any other op raises at
translation."""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Protocol, runtime_checkable

import torch
from transformers.core_model_loading import (
    Chunk,
    Concatenate,
    Inkling2LoopDequantizeExperts,
    Inkling2LoopMergeMessageQueries,
    Inkling2UnpadVocab,
    Interleave,
    PermuteForRope,
    WeightConverter,
    rename_source_key,
)
from transformers.integrations.mxfp4 import Mxfp4Dequantize, convert_moe_packed_tensors

from halo.model_loading.checkpoint_keys import CheckpointKeyPlan, ConversionGroup, is_expert_bank_merge


@dataclass(frozen=True)
class Deinterleave:
    """Undo an element-interleaved pair layout along ``dim``; the exact inverse of transformers' ``Interleave``."""

    dim: int

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        shape = list(tensor.shape)
        shape[self.dim : self.dim + 1] = [shape[self.dim] // 2, 2]
        return tensor.reshape(shape).transpose(self.dim, self.dim + 1).reshape(tensor.shape).contiguous()


@dataclass(frozen=True)
class TakeChunk:
    """One equal chunk of the tensor along ``dim``: the per-target half of a fan-out entry."""

    dim: int
    index: int
    count: int

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return torch.chunk(tensor, self.count, dim=self.dim)[self.index].contiguous()


@dataclass(frozen=True)
class TakeRows:
    """The first ``rows`` rows on dim 0, equal to transformers' ``Inkling2UnpadVocab``: the release stores its
    unembedding padded past the real vocabulary, which the live head holds unpadded."""

    rows: int

    @property
    def dim(self) -> int:
        return 0

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor[: self.rows].contiguous()


@dataclass(frozen=True)
class PermuteRope:
    """Complex-RoPE (interleaved-pair) rows to split-halves on dim 0, equal to transformers' ``PermuteForRope``."""

    n_heads: int
    inverse: bool = False

    @property
    def dim(self) -> int:
        return 0

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        half = tensor.shape[0] // self.n_heads // 2
        head_shape = (2, half) if self.inverse else (half, 2)
        permuted = tensor.reshape(self.n_heads, *head_shape, *tensor.shape[1:]).transpose(1, 2)
        return permuted.reshape(tensor.shape).contiguous()


@runtime_checkable
class FanIn(Protocol):
    """An op that leads a multi-source pipeline: the materializer reads ``siblings`` (further disk keys, in declared
    order) with the first source's read, whole or ranged, and the op combines them. Every other op is a callable on
    one tensor."""

    @property
    def siblings(self) -> tuple[str, ...]: ...

    @property
    def dim(self) -> int:
        """The first dim the op changes, which an expert-sharded read must not split."""
        ...

    def combine(self, first: torch.Tensor, siblings: Sequence[torch.Tensor]) -> torch.Tensor: ...


@dataclass(frozen=True)
class Concat:
    """Fan-in of a multi-source entry, mirroring transformers' ``Concatenate``."""

    dim: int
    siblings: tuple[str, ...]

    def combine(self, first: torch.Tensor, siblings: Sequence[torch.Tensor]) -> torch.Tensor:
        return torch.cat([first, *siblings], dim=self.dim)


@dataclass(frozen=True)
class MergeMessageQueries:
    """Fan-in of Inkling-2-Mini's message queries, mirroring transformers' ``Inkling2LoopMergeMessageQueries``: the
    release's ``[2 * L, H]`` query-and-MLP queries (the first source) and key-and-value queries (``siblings``) into the
    live ``[L, 4, H]``, each looped layer's query, key, value and MLP queries in that order."""

    siblings: tuple[str, ...]

    @property
    def dim(self) -> int:
        return 0

    def combine(self, first: torch.Tensor, siblings: Sequence[torch.Tensor]) -> torch.Tensor:
        (key_value,) = siblings
        queries, key_value = first.unflatten(0, (-1, 2)), key_value.unflatten(0, (-1, 2))
        return torch.cat([queries[:, :1], key_value, queries[:, 1:]], dim=1).contiguous()


def merges_message_queries(entry) -> bool:
    return isinstance(entry, WeightConverter) and any(
        isinstance(op, Inkling2LoopMergeMessageQueries) and not op.inverse for op in entry.operations
    )


@dataclass(frozen=True)
class DequantizeLoopExperts:
    """Fan-in of an Inkling-2-Mini release expert tensor, mirroring transformers' ``Inkling2LoopDequantizeExperts``:
    the packed ``w13``/``w2`` weight (the first source) with its block scales, and on an NVFP4 layer its per-expert
    ``amax`` and the ``outer_scale_denominator`` (``siblings``), decoded at fp32. ``from_pretrained`` rounds the result
    to the parameter's bf16; an fp32-master reread keeps it whole. Planned only by that reread, which reads each tensor
    whole: the denominator has no expert dim to range over."""

    siblings: tuple[str, ...]

    @property
    def dim(self) -> int:
        return 0

    def combine(self, first: torch.Tensor, siblings: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(siblings) not in (1, 3):
            raise ValueError(
                f"Inkling-2-Mini expert tensor with siblings {self.siblings}: expected its block scales, and on an "
                "NVFP4 layer also its amax and outer_scale_denominator. Plan it through lazy_key_mapping, which "
                "passes the siblings the checkpoint stores for the layer."
            )
        scale, *nvfp4 = siblings
        num_experts, rows = first.shape[:2]
        block_scale = scale.float()
        if not nvfp4:
            values = first.float().view(*block_scale.shape, 32) * torch.exp2(block_scale - 127)[..., None]
            return values.reshape(num_experts, rows, -1)
        amax, denominator = nvfp4
        e2m1 = torch.tensor(Inkling2LoopDequantizeExperts.E2M1_VALUES, device=first.device)
        byte = torch.arange(256, device=first.device)
        byte_to_values = torch.stack((e2m1[byte & 0xF], e2m1[byte >> 4]), dim=-1)
        values = byte_to_values[first.to(torch.uint8).long()].view(*block_scale.shape, 16) * block_scale[..., None]
        values = values * (amax.float() / denominator.float())[:, None, None, None]
        return values.reshape(num_experts, rows, -1)


def dequantizes_loop_experts(entry) -> bool:
    """Whether ``entry`` is transformers' Inkling-2-Mini expert dequantize, four release sources into one weight."""
    return isinstance(entry, WeightConverter) and any(
        isinstance(op, Inkling2LoopDequantizeExperts) for op in entry.operations
    )


# The projections a native MXFP4 gpt-oss checkpoint stores as ``<proj>_blocks`` and ``<proj>_scales``.
MXFP4_PROJECTIONS = ("gate_up_proj", "down_proj")

_MXFP4_OMP_CPP = r"""
#include <cstdint>
#include <cstring>

extern "C" void halo_mxfp4_decode_omp(
    const uint8_t* __restrict__ blocks,
    const uint8_t* __restrict__ scales,
    const uint16_t* __restrict__ lut,
    uint16_t* __restrict__ out,
    int64_t E,
    int64_t R,
    int64_t G,
    int64_t W
) {
    const int64_t K = G * 2 * W;
    constexpr int64_t RT = 32;
    constexpr int64_t WT = 16;

    #pragma omp parallel for collapse(2) schedule(static)
    for (int64_t e = 0; e < E; ++e) {
        for (int64_t g = 0; g < G; ++g) {
            uint16_t tile[2 * WT][RT];
            for (int64_t r0 = 0; r0 < R; r0 += RT) {
                const int64_t r_len = (r0 + RT <= R) ? RT : (R - r0);
                for (int64_t w0 = 0; w0 < W; w0 += WT) {
                    const int64_t w_len = (w0 + WT <= W) ? WT : (W - w0);
                    for (int64_t dr = 0; dr < r_len; ++dr) {
                        const int64_t r = r0 + dr;
                        const uint32_t sc = scales[(e * R + r) * G + g];
                        const uint16_t* __restrict__ lut_sc = lut + (sc << 9);
                        const uint8_t* __restrict__ blk_ptr = blocks + (((e * R + r) * G + g) * W + w0);
                        for (int64_t dw = 0; dw < w_len; ++dw) {
                            const uint32_t b = blk_ptr[dw];
                            tile[2 * dw][dr] = lut_sc[2 * b];
                            tile[2 * dw + 1][dr] = lut_sc[2 * b + 1];
                        }
                    }
                    const int64_t k_base = (g * W + w0) * 2;
                    uint16_t* __restrict__ out_base = out + e * K * R + k_base * R + r0;
                    for (int64_t dk = 0; dk < 2 * w_len; ++dk) {
                        std::memcpy(out_base + dk * R, tile[dk], static_cast<size_t>(r_len) * sizeof(uint16_t));
                    }
                }
            }
        }
    }
}
"""

_MXFP4_LOCK = threading.Lock()
_MXFP4_CPU_LUT: torch.Tensor | None = None
_MXFP4_OMP_FN: Callable | None = None
_MXFP4_OMP_PROBED = False


def _mxfp4_pair_lut_cpu() -> torch.Tensor:
    """Exact ``[256, 256, 2]`` bfloat16 table over all ``(e8m0_scale, packed_byte)`` pairs, built once from upstream's
    ``convert_moe_packed_tensors`` so subnormals (code 0), infinities (code 255), and rounding bits match bit-for-bit."""
    global _MXFP4_CPU_LUT
    if _MXFP4_CPU_LUT is not None:
        return _MXFP4_CPU_LUT
    with _MXFP4_LOCK:
        if _MXFP4_CPU_LUT is None:
            all_bytes = torch.arange(256, dtype=torch.uint8).view(1, 1, 16, 16).expand(1, 256, 16, 16).contiguous()
            all_scales = torch.arange(256, dtype=torch.uint8).view(1, 256, 1).expand(1, 256, 16).contiguous()
            decoded = convert_moe_packed_tensors(all_bytes, all_scales)[0]
            _MXFP4_CPU_LUT = decoded.transpose(0, 1).contiguous().reshape(256, 256, 2)
    return _MXFP4_CPU_LUT


def _mxfp4_omp_kernel() -> Callable | None:
    """Compile and load the OpenMP cache-blocked LUT decode-and-transpose shared library in ``/tmp`` once per host."""
    global _MXFP4_OMP_FN, _MXFP4_OMP_PROBED
    if _MXFP4_OMP_PROBED:
        return _MXFP4_OMP_FN
    with _MXFP4_LOCK:
        if _MXFP4_OMP_PROBED:
            return _MXFP4_OMP_FN
        _MXFP4_OMP_PROBED = True
        cxx = shutil.which("g++") or shutil.which("c++")
        if cxx is None:
            return None
        digest = hashlib.sha256(_MXFP4_OMP_CPP.encode("utf-8")).hexdigest()[:16]
        tmp_root = Path(tempfile.gettempdir())
        so_path = tmp_root / f"halo_mxfp4_decode_{digest}.so"
        if not so_path.is_file():
            pid = os.getpid()
            src_path = tmp_root / f"halo_mxfp4_decode_{digest}_{pid}.cpp"
            tmp_so = tmp_root / f"halo_mxfp4_decode_{digest}_{pid}.so"
            try:
                src_path.write_text(_MXFP4_OMP_CPP, encoding="utf-8")
                res = subprocess.run(
                    [cxx, "-O3", "-fopenmp", "-shared", "-fPIC", str(src_path), "-o", str(tmp_so)],
                    capture_output=True,
                    check=False,
                )
                if res.returncode == 0 and tmp_so.is_file():
                    os.replace(tmp_so, so_path)
            finally:
                src_path.unlink(missing_ok=True)
                tmp_so.unlink(missing_ok=True)
        if not so_path.is_file():
            return None
        try:
            lib = ctypes.CDLL(str(so_path))
            fn = lib.halo_mxfp4_decode_omp
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.c_int64,
            ]
            fn.restype = None
            _MXFP4_OMP_FN = fn
        except OSError:
            _MXFP4_OMP_FN = None
    return _MXFP4_OMP_FN


@dataclass(frozen=True)
class Mxfp4Decode:
    """Fan-in of a native MXFP4 expert tensor: leads the ``<proj>_blocks`` pipeline (uint8 ``[E, R, G, 16]``), with
    ``siblings`` its ``<proj>_scales`` key (uint8 e8m0 ``[E, R, G]``), and decodes bit-identically to transformers'
    ``convert_moe_packed_tensors`` into gpt-oss's bf16 matmul layout ``[E, G * 32, R]``. The ranged read of the expert
    dim stands, and it brings in the packed blocks and scales of every expert the rank owns."""

    siblings: tuple[str, ...]

    @property
    def dim(self) -> int:
        """It never touches the expert dim 0."""
        return 1

    def combine(self, first: torch.Tensor, siblings: Sequence[torch.Tensor]) -> torch.Tensor:
        blocks, (scales,) = first, siblings
        if blocks.dtype != torch.uint8 or scales.dtype != torch.uint8 or blocks.shape[:-1] != scales.shape:
            raise ValueError(
                f"MXFP4 expert tensor {self.siblings[0]!r}: expected uint8 blocks [E, R, G, 16] and uint8 scales "
                f"[E, R, G], got {blocks.dtype} {tuple(blocks.shape)} and {scales.dtype} {tuple(scales.shape)}."
            )
        experts, rows, groups, width = blocks.shape
        out = torch.empty(experts, groups * 2 * width, rows, dtype=torch.bfloat16, device=blocks.device)
        if out.numel() == 0:
            return out
        lut_cpu = _mxfp4_pair_lut_cpu()
        omp_fn = _mxfp4_omp_kernel() if blocks.is_cpu else None
        if omp_fn is not None:
            blk_c = blocks.contiguous()
            sc_c = scales.contiguous()
            lut_i16 = lut_cpu.view(torch.int16)
            out_i16 = out.view(torch.int16)
            omp_fn(
                blk_c.data_ptr(),
                sc_c.data_ptr(),
                lut_i16.data_ptr(),
                out_i16.data_ptr(),
                experts,
                rows,
                groups,
                width,
            )
            return out
        lut = lut_cpu if blocks.is_cpu else lut_cpu.to(blocks.device)
        unpacked = lut[scales.to(torch.int32).unsqueeze(-1), blocks.to(torch.int32)]
        out.copy_(unpacked.reshape(experts, rows, groups * 2 * width).transpose(1, 2))
        return out


def is_mxfp4_dequantize(entry) -> bool:
    """Whether ``entry`` is transformers' MXFP4 dequantize: ``<proj>_blocks`` and ``<proj>_scales`` into ``<proj>``."""
    return isinstance(entry, WeightConverter) and any(isinstance(op, Mxfp4Dequantize) for op in entry.operations)


def mxfp4_dequantize_conversions() -> list[WeightConverter]:
    """The entries ``from_pretrained`` plans a native MXFP4 checkpoint with under ``Mxfp4Config(dequantize=True)``, as
    transformers' quantizer declares them. The op is a marker here: the lazy loaders decode with :class:`Mxfp4Decode`."""
    return [
        WeightConverter(
            source_patterns=[f"{proj}_blocks", f"{proj}_scales"],
            target_patterns=proj,
            operations=[Mxfp4Dequantize(None)],
        )
        for proj in MXFP4_PROJECTIONS
    ]


_TensorOp = Deinterleave | TakeChunk | PermuteRope | TakeRows
# A converted disk key's targets: (canonical key, op pipeline) per target.
ConvertTargets = tuple[tuple[str, tuple[FanIn | _TensorOp, ...]], ...]


def _op_kind(op) -> str:
    if isinstance(op, Interleave):
        return "interleave" if not op.inverse else "interleave_inverse"
    if isinstance(op, PermuteForRope):
        return "permute_rope"
    if isinstance(op, Concatenate):
        return "concat"
    if isinstance(op, Inkling2UnpadVocab):
        return "unpad_vocab" if not op.inverse else "unpad_vocab_inverse"
    return "chunk" if isinstance(op, Chunk) else type(op).__name__


def _permute_rope(op: PermuteForRope, config, entry: WeightConverter) -> PermuteRope:
    """The head count transformers' op reads: ``config[.subconfig_key]``'s ``num_attention_heads``, default 1."""
    if config is None or op.permute_layer_names is None:
        raise ValueError(
            f"PermuteForRope for {entry.source_patterns[0]!r} needs the model config for its head "
            f"count and the target names it permutes; got config={config is not None}, "
            f"permute_layer_names={op.permute_layer_names!r}."
        )
    source = getattr(config, op.subconfig_key, config) if op.subconfig_key else config
    return PermuteRope(getattr(source, "num_attention_heads", 1), inverse=op.inverse)


def translate_converter(entry: WeightConverter, config=None) -> tuple[tuple[tuple[_TensorOp, ...], ...], int | None]:
    """A ``WeightConverter`` → its op pipeline per target and a fan-in's concat dim (``None`` for one source).
    Supported: ``[Interleave]``, ``[Chunk]``, ``[Interleave, Chunk]``, ``[Chunk, PermuteForRope]``,
    ``[Inkling2UnpadVocab]``, and ``[Concatenate]`` over several sources; anything else is refused rather than
    materialized incorrectly."""
    ops = tuple(entry.operations)
    targets = tuple(entry.target_patterns)
    multi_source = len(entry.source_patterns) > 1
    kinds = tuple(_op_kind(op) for op in ops)
    concat_dim = None
    if multi_source and (kinds != ("concat",) or len(targets) != 1):
        raise ValueError(
            f"Unsupported multi-source conversion entry {entry.source_patterns} with ops {list(kinds)} → "
            f"{len(targets)} target(s): the lazy loaders express a multi-source entry only as one "
            f"Concatenate into one target."
        )
    if kinds == ("concat",) and multi_source:
        pipelines = ((),)
        concat_dim = ops[0].dim
    elif kinds == ("interleave",) and len(targets) == 1:
        pipelines = ((Deinterleave(ops[0].dim),),)
    elif kinds == ("unpad_vocab",) and len(targets) == 1:
        if config is None:
            raise ValueError(f"Inkling2UnpadVocab for {entry.source_patterns[0]!r} needs the model config's vocab.")
        pipelines = ((TakeRows(config.get_text_config().unpadded_vocab_size),),)
    elif kinds == ("chunk",) and len(targets) > 1:
        pipelines = tuple((TakeChunk(ops[0].dim, i, len(targets)),) for i in range(len(targets)))
    elif kinds == ("interleave", "chunk") and len(targets) > 1:
        pipelines = tuple(
            (Deinterleave(ops[0].dim), TakeChunk(ops[1].dim, i, len(targets))) for i in range(len(targets))
        )
    elif kinds == ("chunk", "permute_rope") and len(targets) > 1:
        permute = _permute_rope(ops[1], config, entry)
        pipelines = tuple(
            (
                TakeChunk(ops[0].dim, i, len(targets)),
                *((permute,) if any(name in t for name in ops[1].permute_layer_names) else ()),
            )
            for i, t in enumerate(targets)
        )
    else:
        raise ValueError(
            f"Unsupported conversion ops {list(kinds)} → {len(targets)} target(s) for "
            f"{entry.source_patterns[0]!r}: the lazy loaders support Interleave/Chunk/PermuteForRope/"
            f"Inkling2UnpadVocab pipelines and a multi-source Concatenate only."
        )
    return pipelines, concat_dim


def _group_targets(group: ConversionGroup, config) -> dict[str, ConvertTargets]:
    """The disk keys of one live converter group → their targets with ops; a fan-in's on its first source."""
    if is_mxfp4_dequantize(group.converter):
        fan_in = Mxfp4Decode
    elif merges_message_queries(group.converter):
        fan_in = MergeMessageQueries
    elif dequantizes_loop_experts(group.converter):
        return _loop_expert_targets(group)
    else:
        pipelines, concat_dim = translate_converter(group.converter, config)
        if concat_dim is None:
            targets = tuple(zip(group.targets, pipelines, strict=True))
            return {key: targets for key, _ in group.parts}
        fan_in = partial(Concat, concat_dim)
    sources = group.converter.source_patterns
    by_source: dict[str, str] = {}
    for key, pattern in group.parts:
        if pattern in by_source:
            raise ValueError(
                f"Checkpoint keys {by_source[pattern]!r} and {key!r} both match source {pattern!r} of the "
                f"multi-source conversion entry producing {group.targets[0]!r}; only one of them can feed it."
            )
        by_source[pattern] = key
    if len(by_source) != len(sources):
        raise ValueError(
            f"Multi-source conversion entry {sources} → {group.targets[0]!r}: the checkpoint carries "
            f"source(s) {sorted(map(sources.index, by_source))} of {list(range(len(sources)))}, so the "
            f"fan-in would materialize a truncated tensor, or for MXFP4 one it cannot decode."
        )
    first, *siblings = (by_source[pattern] for pattern in sources)
    return {first: ((group.targets[0], (fan_in(tuple(siblings)),)),)}


def _loop_expert_targets(group: ConversionGroup) -> dict[str, ConvertTargets]:
    """An Inkling-2-Mini expert entry: :class:`DequantizeLoopExperts` over the sources the layer stores (weight and
    scales, plus amax and denominator on an NVFP4 layer), then the entry's ``Interleave`` as its single-source form. A
    checkpoint holding the weight alone stores it plain (a bf16 save of a trained run, ``convert_to_bf16.py``'s
    output), which transformers' dequantize passes through, so only the ``Interleave`` applies."""
    ops = [op for op in group.converter.operations if not isinstance(op, Inkling2LoopDequantizeExperts)]
    if [_op_kind(op) for op in ops] not in (["interleave"], []):
        raise ValueError(
            f"Inkling-2-Mini expert entry {group.converter.source_patterns} carries {[_op_kind(op) for op in ops]} "
            "after its dequantize; the lazy loaders follow it with one Interleave or nothing. The entry is "
            "transformers' conversion mapping for inkling2_loop: run the image's pinned transformers (5.24.1), or "
            "teach _loop_expert_targets the new op."
        )
    weight, scale, amax, denominator = group.converter.source_patterns
    by_source = {pattern: key for key, pattern in group.parts}
    deinterleave = tuple(Deinterleave(op.dim) for op in ops)
    if set(by_source) == {weight}:
        return {by_source[weight]: ((group.targets[0], deinterleave),)}
    if weight not in by_source or scale not in by_source or (amax in by_source) != (denominator in by_source):
        raise ValueError(
            f"Inkling-2-Mini expert entry producing {group.targets[0]!r}: the checkpoint carries "
            f"{sorted(by_source)}, which is neither a plain weight, an MXFP8 weight and scales nor an NVFP4 weight, "
            "scales, amax and denominator. Load the release as published, re-downloading a shard that lacks a "
            "sibling, or a save with plain expert weights such as scripts/after_training/convert_to_bf16.py writes."
        )
    siblings = tuple(by_source[pattern] for pattern in (scale, amax, denominator) if pattern in by_source)
    pipeline = (DequantizeLoopExperts(siblings), *deinterleave)
    return {by_source[weight]: ((group.targets[0], pipeline),)}


def lazy_key_mapping(plan: CheckpointKeyPlan, config) -> tuple[dict[str, str], dict[str, ConvertTargets]]:
    """Every disk key → the model key it feeds, and every converted key's targets with ops. An expert-bank merge's keys
    keep their per-expert spelling for the ``ExpertFuser``; a partial or doubled fan-in raises."""
    disk_to_model = dict(plan.renamed_by_key)
    converted: dict[str, ConvertTargets] = {}
    for group in plan.groups:
        if is_expert_bank_merge(group.converter):
            unknown = {type(op).__name__ for op in group.converter.operations} - {"MergeModulelist", "Concatenate"}
            if unknown:
                raise ValueError(
                    f"per-expert conversion entry for {group.targets[0]!r}, {group.converter.source_patterns} "
                    f"carries {sorted(unknown)} — the ExpertFuser only reproduces plain "
                    "MergeModulelist/Concatenate merges, so skipping it would silently "
                    "drop a real conversion"
                )
            for key, _ in group.parts:
                disk_to_model[key], _ = rename_source_key(key, plan.renamings, [], plan.base_model_prefix, plan.live)
            continue
        disk_to_model.update((key, group.targets[0]) for key, _ in group.parts)
        if any(target in plan.live for target in group.targets):
            converted.update(_group_targets(group, config))
    return disk_to_model, converted
