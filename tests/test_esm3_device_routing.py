import types

import pytest
import torch

import esm.models.esm3 as esm3_module
from esm.layers.blocks import _add_residual
from esm.layers.geom_attention import GeometricReasoningOriginalImpl
from esm.models.esm3 import OutputHeads
from esm.models.esm3 import resolve_esm3_device
from esm.utils.misc import fp32_autocast_context
from esm.utils.structure.affine3d import Affine3D


def _fake_device_factory(monkeypatch):
    def fake_device(value):
        return types.SimpleNamespace(type=str(value).split(":", 1)[0])

    monkeypatch.setattr(esm3_module.torch, "device", fake_device)


def test_automatic_resolution_prefers_genuinely_available_musa(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch, "musa", types.SimpleNamespace(is_available=lambda: True), raising=False
    )
    _fake_device_factory(monkeypatch)
    assert resolve_esm3_device().type == "musa"


def test_automatic_resolution_does_not_silently_substitute_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch, "musa", types.SimpleNamespace(is_available=lambda: True), raising=False
    )
    selected = []

    def fake_device(value):
        selected.append(value)
        return types.SimpleNamespace(type=str(value).split(":", 1)[0])

    monkeypatch.setattr(esm3_module.torch, "device", fake_device)
    assert resolve_esm3_device().type == "musa"
    assert selected == ["musa"]


def test_explicit_cpu_is_preserved_even_when_accelerators_are_available(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch, "musa", types.SimpleNamespace(is_available=lambda: True), raising=False
    )
    assert resolve_esm3_device("cpu").type == "cpu"


def test_explicit_unavailable_musa_fails_closed(monkeypatch):
    monkeypatch.setattr(
        torch, "musa", types.SimpleNamespace(is_available=lambda: False), raising=False
    )
    with pytest.raises(RuntimeError, match="MUSA was requested"):
        resolve_esm3_device("musa")


def test_musa_inference_preserves_fp32_execution(monkeypatch):
    captured = []

    class FakeContext:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    def fake_autocast(*, device_type, dtype):
        captured.append((device_type, dtype))
        return FakeContext()

    monkeypatch.setattr(esm3_module.torch, "autocast", fake_autocast)
    with esm3_module._inference_autocast(types.SimpleNamespace(type="musa")):
        pass
    assert captured == []


def test_cuda_inference_retains_bfloat16_autocast(monkeypatch):
    captured = []

    class FakeContext:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    def fake_autocast(*, device_type, dtype):
        captured.append((device_type, dtype))
        return FakeContext()

    monkeypatch.setattr(esm3_module.torch, "autocast", fake_autocast)
    with esm3_module._inference_autocast(types.SimpleNamespace(type="cuda")):
        pass
    assert captured == [("cuda", torch.bfloat16)]


def test_vqvae_geometry_autocast_uses_input_backend(monkeypatch):
    captured = []

    class FakeContext:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    def fake_autocast(device_type, **kwargs):
        captured.append((device_type, kwargs))
        return FakeContext()

    monkeypatch.setattr(torch.amp, "autocast", fake_autocast)
    import esm.models.vqvae as vqvae_module

    from esm.models.vqvae import StructureTokenEncoder

    coords = torch.zeros(1, 2, 3, 3)
    mask = torch.ones(1, 2, dtype=torch.bool)
    monkeypatch.setattr(vqvae_module, "knn_graph", lambda *args, **kwargs: (torch.zeros(1), torch.zeros(1)))
    StructureTokenEncoder.find_knn_edges(coords, mask, mask, knn=1)
    assert captured[-1][0] == "cpu"


def test_musa_residual_accumulation_preserves_identical_input_update():
    residual_stream = torch.tensor([256.0], dtype=torch.bfloat16)
    update = torch.tensor([0.5], dtype=torch.bfloat16)
    cpu_expected = residual_stream.float() + update.float()

    corrected = _add_residual(residual_stream, update, 1.0, "musa")
    disabled = _add_residual(residual_stream, update, 1.0, "cpu")

    assert corrected.dtype == torch.float32
    assert torch.equal(corrected, cpu_expected)
    assert not torch.equal(disabled.float(), cpu_expected)


def test_output_embeddings_remain_the_raw_residual_stream():
    heads = OutputHeads(d_model=4)
    post_norm = torch.randn(1, 2, 4)
    raw_pre_norm = post_norm * 1000
    output = heads(post_norm, raw_pre_norm)
    mutated = heads(post_norm, raw_pre_norm + 1)

    assert output.embeddings is raw_pre_norm
    assert torch.equal(mutated.embeddings, raw_pre_norm + 1)
    for name in (
        "sequence_logits",
        "structure_logits",
        "secondary_structure_logits",
        "sasa_logits",
        "function_logits",
        "residue_logits",
    ):
        assert torch.equal(getattr(mutated, name), getattr(output, name))


def test_geometric_reasoning_restores_model_activation_dtype():
    layer = GeometricReasoningOriginalImpl(c_s=4, v_heads=1).to(torch.bfloat16)
    model_input = torch.randn(1, 2, 4, dtype=torch.bfloat16)
    frames = Affine3D.identity((1, 2), dtype=torch.float32)
    mask = torch.ones(1, 2, dtype=torch.bool)
    ids = torch.zeros(1, 2, dtype=torch.int64)
    output = layer(model_input, frames, mask, ids, ids)
    assert output.dtype == model_input.dtype
    assert torch.isfinite(output).all()


def test_rotation_matrix_aligns_points_to_fp32_frames():
    frames = Affine3D.identity((1, 2), dtype=torch.float32)
    points = torch.randn(1, 2, 1, 3, dtype=torch.bfloat16)
    output = frames.rot[..., None].apply(points)
    assert output.dtype == frames.dtype
    assert torch.isfinite(output).all()


def test_fp32_autocast_context_uses_first_class_musa(monkeypatch):
    captured = []

    class FakeContext:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    def musa_autocast(*args, **kwargs):
        captured.append((args, kwargs))
        return FakeContext()

    monkeypatch.setattr(
        torch,
        "musa",
        types.SimpleNamespace(amp=types.SimpleNamespace(autocast=musa_autocast)),
        raising=False,
    )
    monkeypatch.setattr(
        torch.amp, "autocast", lambda *a, **k: pytest.fail("MUSA aliased")
    )
    with fp32_autocast_context("musa"):
        pass
    assert captured == [((), {"enabled": False})]
