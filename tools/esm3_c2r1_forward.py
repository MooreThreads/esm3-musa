#!/usr/bin/env python3
"""Execute the frozen ESM3 C2R1 CPU reference or one logical-MUSA comparison."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch

from esm.models.esm3 import ESM3
from esm.sdk.api import ESMProteinTensor, LogitsConfig


REVISION = "47f0545b2b6daf26a93439a3cd610f4f7f3d5478"
MODEL_FILE = Path("data/weights/esm3_sm_open_v1.pth")
MODEL_BYTES = 2_803_646_068
MODEL_SHA256 = "5ead5a135c658068db6a4f1b933e72d6110992c4668822e1c0e2dcc53e38acd9"
SEED = 20260806
RTOL = 0.05
ATOL = 0.1
EXPECTED_SHAPES = {
    "sequence_logits": (1, 5, 64),
    "structure_logits": (1, 5, 4096),
    "secondary_structure_logits": (1, 5, 11),
    "sasa_logits": (1, 5, 19),
    "function_logits": (1, 5, 8, 260),
    "residue_logits": (1, 5, 1478),
    "embeddings": (1, 5, 1536),
}


def residual_producer_name(index: int) -> str:
    if index < 3:
        return (
            "block_00.attention_residual",
            "block_00.geometric_residual",
            "block_00.ffn_residual",
        )[index]
    block_index, stage = divmod(index - 3, 2)
    return f"block_{block_index + 1:02d}.{'attention' if stage == 0 else 'ffn'}_residual"


def install_residual_probe():
    import esm.layers.blocks as blocks_module

    original = blocks_module._add_residual
    state = {"actual": {}, "legacy": {}, "legacy_stream": None}

    def capture(x, residual, scaling_factor, device_type):
        output = original(x, residual, scaling_factor, device_type)
        name = residual_producer_name(len(state["actual"]))
        state["actual"][name] = output.detach()
        if device_type == "musa":
            legacy_stream = state["legacy_stream"]
            if legacy_stream is None:
                legacy_stream = x.detach()
            legacy_stream = original(
                legacy_stream, residual.detach(), scaling_factor, "cpu"
            )
            state["legacy_stream"] = legacy_stream
            state["legacy"][name] = legacy_stream.detach()
        return output

    blocks_module._add_residual = capture

    def restore():
        blocks_module._add_residual = original

    return state, restore


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify_snapshot_file(model_root: Path) -> Path:
    model_file = model_root / MODEL_FILE
    size = model_file.stat().st_size
    actual_sha256 = sha256(model_file)
    print(
        f"snapshot_revision={REVISION} file={MODEL_FILE} bytes={size} "
        f"sha256={actual_sha256}",
        flush=True,
    )
    if size != MODEL_BYTES or actual_sha256 != MODEL_SHA256:
        raise RuntimeError("frozen model file identity mismatch")
    return model_file


def build_model(model_root: Path, device: torch.device) -> ESM3:
    import esm.pretrained as pretrained
    from esm.utils.constants import esm3 as esm3_constants

    pretrained.data_root = lambda _model: model_root
    esm3_constants.data_root = lambda _model: model_root
    model = ESM3.from_pretrained(device=device)
    if device.type == "cpu":
        model = model.to(torch.float32)
    expected_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    parameter_dtypes = {parameter.dtype for parameter in model.parameters()}
    if parameter_dtypes != {expected_dtype}:
        raise RuntimeError(
            f"unexpected parameter dtypes: {sorted(map(str, parameter_dtypes))}"
        )
    print(
        f"model_device={model.device} parameter_dtype={expected_dtype} ",
        f"parameter_count={sum(parameter.numel() for parameter in model.parameters())}",
        flush=True,
    )
    return model


def frozen_input(device: torch.device) -> ESMProteinTensor:
    return ESMProteinTensor(
        sequence=torch.tensor([0, 4, 5, 6, 2], dtype=torch.int64, device=device)
    )


def run_forward(model: ESM3, device: torch.device) -> dict[str, torch.Tensor]:
    output = model.logits(
        frozen_input(device),
        LogitsConfig(
            sequence=True,
            structure=True,
            secondary_structure=True,
            sasa=True,
            function=True,
            residue_annotations=True,
            return_embeddings=True,
        ),
    )
    mapped = {
        "sequence_logits": output.logits.sequence,
        "structure_logits": output.logits.structure,
        "secondary_structure_logits": output.logits.secondary_structure,
        "sasa_logits": output.logits.sasa,
        "function_logits": output.logits.function,
        "residue_logits": output.residue_annotation_logits,
        "embeddings": output.embeddings,
    }
    tensors = {name: tensor.detach().to("cpu", torch.float32) for name, tensor in mapped.items()}
    for name, tensor in tensors.items():
        if tuple(tensor.shape) != EXPECTED_SHAPES[name]:
            raise RuntimeError(
                f"shape mismatch for {name}: {tuple(tensor.shape)} != {EXPECTED_SHAPES[name]}"
            )
        if not torch.isfinite(tensor).all():
            raise RuntimeError(f"non-finite values in {name}")
        print(
            f"output={name} shape={list(tensor.shape)} dtype={tensor.dtype} "
            f"min={tensor.min().item():.9g} max={tensor.max().item():.9g} "
            f"mean={tensor.mean().item():.9g}",
            flush=True,
        )
    return tensors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("cpu", "musa"))
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--trace-reference", type=Path, required=True)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    verify_snapshot_file(args.model_root)
    device = torch.device("cpu" if args.mode == "cpu" else "musa:0")
    if device.type == "musa" and not torch.musa.is_available():
        raise RuntimeError("logical MUSA route requested but unavailable")
    print(
        f"seed={SEED} route={args.mode} device={device} "
        f"cuda_available={torch.cuda.is_available()} musa_available={torch.musa.is_available()}",
        flush=True,
    )

    model = build_model(args.model_root, device)
    residual_probe, restore_residual_add = install_residual_probe()
    if args.mode == "musa":
        torch.musa.reset_peak_memory_stats(device)
    actual = run_forward(model, device)
    restore_residual_add()
    actual_trace = {
        name: tensor.to("cpu", torch.float32)
        for name, tensor in residual_probe["actual"].items()
    }
    if len(actual_trace) != 97:
        raise RuntimeError(f"unexpected residual producer count: {len(actual_trace)}")
    if args.mode == "cpu":
        if args.reference.exists():
            frozen = torch.load(args.reference, map_location="cpu", weights_only=True)
            for name in actual:
                if not torch.equal(actual[name], frozen[name]):
                    raise RuntimeError(f"frozen CPU oracle changed for {name}")
            print("cpu_oracle_unchanged=True outputs=7", flush=True)
        else:
            torch.save(actual, args.reference)
        torch.save(actual_trace, args.trace_reference)
        print(
            f"cpu_reference={args.reference} outputs={len(actual)} "
            f"residual_producers={len(actual_trace)}",
            flush=True,
        )
        return

    reference = torch.load(args.reference, map_location="cpu", weights_only=True)
    trace_reference = torch.load(
        args.trace_reference, map_location="cpu", weights_only=True
    )
    first_actual_failure = None
    for name, tensor in actual_trace.items():
        if not torch.allclose(
            tensor, trace_reference[name], rtol=RTOL, atol=ATOL, equal_nan=False
        ):
            first_actual_failure = name
            break
    print(
        f"residual_trace_producers={len(actual_trace)} "
        f"first_corrected_divergence={first_actual_failure}",
        flush=True,
    )
    if first_actual_failure is not None:
        raise RuntimeError(f"corrected residual producer failed: {first_actual_failure}")

    legacy_trace = {
        name: tensor.to("cpu", torch.float32)
        for name, tensor in residual_probe["legacy"].items()
    }
    first_legacy_failure = next(
        (
            name
            for name, tensor in legacy_trace.items()
            if not torch.allclose(
                tensor,
                trace_reference[name],
                rtol=RTOL,
                atol=ATOL,
                equal_nan=False,
            )
        ),
        None,
    )
    print(f"first_disabled_divergence={first_legacy_failure}", flush=True)
    if first_legacy_failure is None:
        if next(model.parameters()).dtype != torch.float32:
            raise RuntimeError("disabled residual accumulation unexpectedly passed")
        print(
            "disabled_residual_control=not_applicable reason=fp32_model_has_no_"
            "lower_precision_residual_stream",
            flush=True,
        )
    else:
        legacy_stream = residual_probe["legacy_stream"]
        if legacy_stream is None:
            raise RuntimeError("legacy residual stream was not captured")
        legacy_output = model.output_heads(
            model.transformer.norm(legacy_stream), legacy_stream
        )
        legacy_mapped = {
            "sequence_logits": legacy_output.sequence_logits,
            "structure_logits": legacy_output.structure_logits,
            "secondary_structure_logits": legacy_output.secondary_structure_logits,
            "sasa_logits": legacy_output.sasa_logits,
            "function_logits": legacy_output.function_logits,
            "residue_logits": legacy_output.residue_logits,
            "embeddings": legacy_output.embeddings,
        }
        for name, tensor in legacy_mapped.items():
            counterfactual = tensor.detach().to("cpu", torch.float32)
            passed = torch.allclose(
                counterfactual,
                reference[name],
                rtol=RTOL,
                atol=ATOL,
                equal_nan=False,
            )
            print(f"disabled_comparison={name} pass={passed}", flush=True)
            if name == "embeddings" and passed:
                raise RuntimeError("disabled embeddings counterfactual unexpectedly passed")
            if name != "embeddings" and not passed:
                raise RuntimeError(f"disabled counterfactual regressed {name}")

    torch.musa.synchronize(device)
    peak_memory = torch.musa.max_memory_allocated(device)
    if peak_memory <= 0:
        raise RuntimeError("logical MUSA forward recorded no allocated memory")
    print(f"musa_forward_count=1 peak_memory_allocated={peak_memory}", flush=True)
    for name in actual:
        difference = (actual[name] - reference[name]).abs()
        passed = torch.allclose(
            actual[name], reference[name], rtol=RTOL, atol=ATOL, equal_nan=False
        )
        print(
            f"comparison={name} pass={passed} max_abs={difference.max().item():.9g} "
            f"mean_abs={difference.mean().item():.9g} rtol={RTOL} atol={ATOL}",
            flush=True,
        )
        if not passed:
            raise RuntimeError(f"comparison failed for {name}")
    print("comparison_result=PASS outputs=7", flush=True)


if __name__ == "__main__":
    main()
