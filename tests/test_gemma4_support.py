# SPDX-License-Identifier: GPL-2.0-only OR LicenseRef-PolyForm-Shield-1.0.0
"""Tests for Gemma 4 26B A4B MoE support: `arch` slot lookup, `requant.group_for` odd
projection input widths, `expert_qmv` GeGLU & per-projection group safety, and `home` /
`demand` sizing."""
import json

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models.switch_layers import SwitchGLU
from mlx_vlm.models.gemma4 import language as gemma4_lang

from quanteeze import arch, demand, expert_qmv, fitting, home, requant


def test_group_for_falls_back_to_divisible_smaller_groups():
    assert requant.group_for(2816, 128) == 128
    assert requant.group_for(704, 128) == 64
    assert requant.group_for(192, 128) == 64
    assert requant.group_for(96, 128) == 32
    assert requant.group_for(96, 64) == 32
    with pytest.raises(ValueError, match='no group of 128 or under'):
        requant.group_for(50, 128)


def test_effective_format_accounts_for_odd_in_dims():
    assert requant.effective_format(2, 2816) == (2, 128, 'affine')
    assert requant.effective_format(2, 704) == (2, 64, 'affine')
    assert requant.effective_format(3, 704) == (3, 64, 'affine')
    assert requant.effective_format(1, 704) == (1, 64, 'affine')
    assert requant.effective_format('q2_k', 704)[1:] == (64, 'affine')
    assert requant.effective_format('q2_k', 96)[1:] == (32, 'affine')
    assert requant.effective_format(2, 96) == (2, 32, 'affine')
    assert requant.effective_format('mxfp4', 704) == (4, 32, 'mxfp4')
    with pytest.raises(ValueError, match='no group of 64 or under'):
        requant.effective_format('mxfp4', 80)


def test_requant_quantize_704_inputs_runs_gather_qmm():
    mx.random.seed(17)
    for out_d, in_d in ((256, 192), (128, 704)):
        w = (mx.random.normal((2, out_d, in_d)) * 0.2).astype(mx.bfloat16)
        wq, scales, biases = requant.quantize(w, 2, 128)
        mx.eval(wq, scales, biases)
        assert scales.shape == (2, out_d, in_d // 64)
        assert biases.shape == (2, out_d, in_d // 64)
        dq = requant.dequantize(wq, scales, biases, group_size=64, bits=2, dtype=mx.bfloat16)
        x = mx.ones((1, 1, 1, in_d), dtype=mx.bfloat16)
        y = mx.gather_qmm(
            x, wq, scales, biases,
            rhs_indices=mx.array([0], dtype=mx.uint32),
            transpose=True, group_size=64, bits=2,
        )
        mx.eval(dq, y)
        assert dq.shape == (2, out_d, in_d)
        assert y.shape == (1, 1, 1, out_d)


def _make_gemma4_layer(hidden=256, inner=192, num_experts=4, bits=4, group_size=64):
    sw = SwitchGLU(
        input_dims=hidden,
        hidden_dims=inner,
        num_experts=num_experts,
        bias=False,
        activation=gemma4_lang.GeGLU(),
    )
    sw.set_dtype(mx.bfloat16)
    if bits is not None:
        nn.quantize(sw, group_size=group_size, bits=bits)
    experts = nn.Module()
    experts.switch_glu = sw
    layer = nn.Module()
    layer.experts = experts
    return layer


def test_gemma4_layout_lower_expert_qmv_demand_and_uniform_bytes(tmp_path, monkeypatch):
    mx.random.seed(23)
    hidden, inner, num_experts = 256, 192, 8
    layer = _make_gemma4_layer(hidden=hidden, inner=inner, num_experts=num_experts, bits=None)
    assert arch.switch_of(layer) is layer.experts.switch_glu

    tensors = {}
    for p in ('gate_proj', 'up_proj', 'down_proj'):
        w = getattr(layer.experts.switch_glu, p).weight.astype(mx.bfloat16)
        getattr(layer.experts.switch_glu, p).weight = w
        tensors[f'layers.0.experts.switch_glu.{p}.weight'] = w
    mx.eval(*tensors.values())

    ckpt_dir = tmp_path / 'gemma4_toy'
    ckpt_dir.mkdir()
    (ckpt_dir / 'config.json').write_text(json.dumps({'num_hidden_layers': 1}), encoding='utf-8')
    mx.save_safetensors(str(ckpt_dir / 'model.safetensors'), tensors)

    ub_map, stock_bits = home.uniform_bytes(ckpt_dir)
    assert stock_bits == 16
    expected_2bit = (
        2 * fitting.quantized_bytes(num_experts * inner * hidden, 2, group=128)
        + fitting.quantized_bytes(num_experts * hidden * inner, 2, group=64)
    )
    assert ub_map[2] == expected_2bit

    class ToyLM(nn.Module):
        def __init__(self, layers):
            super().__init__()
            self.layers = layers

    # 1. Verify expert_qmv rejects fused SwiGLU on GeGLU even when group_sizes match (bits=4, gs=64)
    layer_4b = _make_gemma4_layer(hidden=hidden, inner=inner, num_experts=num_experts, bits=4, group_size=64)
    mx.eval(layer_4b.parameters())
    x = (mx.random.normal((1, 1, hidden)) * 0.25).astype(mx.bfloat16)
    idx = mx.array([[[0, 2]]], dtype=mx.uint32)
    mx.eval(x, idx)

    monkeypatch.setattr(expert_qmv, 'CHOICE', {})
    monkeypatch.setattr(expert_qmv, 'CHECKED', {})
    monkeypatch.setattr(expert_qmv, 'STATS', dict(served=0, fused=0, checked=0, mismatched=0))
    monkeypatch.setattr(expert_qmv, 'ON', [True])
    monkeypatch.setattr(expert_qmv, 'FUSED', [True])

    sw4 = layer_4b.experts.switch_glu
    assert not expert_qmv.fusable(sw4, x)
    want4 = expert_qmv.stock(sw4, x, idx)
    got4 = expert_qmv.decode(sw4, x, idx)
    mx.eval(want4, got4)
    assert mx.array_equal(got4, want4).item()
    assert expert_qmv.STATS['fused'] == 0

    # 2. Lower BF16 checkpoint to 2-bit: gate/up use gs=128, down_proj uses gs=64
    model_2b = ToyLM([layer])
    requant.lower_model(model_2b.layers, ckpt_dir, 2)
    sw2 = layer.experts.switch_glu
    assert sw2.gate_proj.group_size == 128
    assert sw2.up_proj.group_size == 128
    assert sw2.down_proj.group_size == 64
    assert not expert_qmv.fusable(sw2, x)

    want2 = expert_qmv.stock(sw2, x, idx)
    got2 = expert_qmv.decode(sw2, x, idx)
    mx.eval(want2, got2)
    assert mx.array_equal(got2, want2).item()

    # Key distinguishes different down_proj group sizes & activations
    k4 = expert_qmv.key(sw4, x, idx)
    k2 = expert_qmv.key(sw2, x, idx)
    assert k4 != k2
    assert 'GeGLU' in k2[4]

    # 3. Demand + requant.Flat(2) sets down_proj.group_size == 64 and executes cleanly
    layer_dem = _make_gemma4_layer(hidden=hidden, inner=inner, num_experts=num_experts, bits=None)
    for p in ('gate_proj', 'up_proj', 'down_proj'):
        getattr(layer_dem.experts.switch_glu, p).weight = tensors[f'layers.0.experts.switch_glu.{p}.weight']
    mx.eval(layer_dem.parameters())
    flat = requant.Flat(ckpt_dir, 2)
    dem = demand.Demand(ToyLM([layer_dem]), flat, budget_bytes=10**8, workers=1)
    try:
        d_sw = dem.switches[0]
        assert d_sw.gate_proj.group_size == 128
        assert d_sw.down_proj.group_size == 64
        out_dem = d_sw(x, idx)
        mx.eval(out_dem)
        assert mx.array_equal(out_dem, want2).item()
    finally:
        dem.close()
