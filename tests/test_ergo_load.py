"""Amazon Ergo as Quanteeze loads it: mlx-vlm's own load of the published layout (its config saying nothing of its
experts' MXFP4: the model's sanitize makes them MXFP4 layers), the matrices beside the experts quantized to
QUANTEEZE_NON_EXPERT_BITS (the token embedding left where the SSD reads it), the float32 token embedding read from the
checkpoint (`tok_embeddings`), and the thinking marks the tokenizer's config declares."""
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import pytest

import quanteeze  # noqa: F401 -- gives mlx-vlm the model
from quanteeze import arch, embed_ssd, thinking_marks
from quanteeze.arch import ergo as ergo_arch

from test_ergo_demand import _load
from test_ergo_model import IDS, TINY, _arch, _published, _weights


@pytest.fixture
def checkpoint(tmp_path):
    model = _arch().Model(_arch().ModelConfig.from_dict(dict(TINY)))
    (tmp_path / 'config.json').write_text(json.dumps(TINY))
    mx.save_safetensors(str(tmp_path / 'model.safetensors'), _published(_weights(model)))
    return tmp_path


def test_mlx_vlm_loads_the_published_layout_with_its_experts_mxfp4(checkpoint, monkeypatch):
    from mlx_vlm.utils import load_model
    monkeypatch.setenv('QUANTEEZE_NON_EXPERT_BITS', 'off')
    loaded = load_model(Path(checkpoint), lazy=False)
    switch = arch.switch_of(loaded.layers[1])
    assert switch.up_proj.mode == 'mxfp4' and switch.down_proj.mode == 'mxfp4'
    assert not ergo_arch.prepare(loaded, checkpoint)                 # nothing left to make MXFP4, nothing to quantize
    assert mx.array_equal(loaded(IDS).logits, _load(checkpoint)(IDS).logits)


def test_the_matrices_beside_the_experts_are_quantized_as_set(checkpoint, monkeypatch):
    monkeypatch.setenv('QUANTEEZE_EMBED_SSD', 'off')
    model = _load(checkpoint)                                          # (prepare: QUANTEEZE_NON_EXPERT_BITS auto = 8)
    layer = model.layers[1]
    quantized = [layer.attention.wqkv, layer.attention.wo, layer.feed_forward.shared.shared_up_proj,
                 layer.feed_forward.shared.shared_down_proj, model.layers[0].feed_forward.up,
                 model.layers[0].feed_forward.down, model.language_model.output,
                 model.language_model.model.embed_tokens]
    assert all(getattr(m, 'bits', None) == 8 and m.group_size == ergo_arch.GROUP for m in quantized)
    assert layer.feed_forward.switch_mlp.up_proj.mode == 'mxfp4'     # the routed experts as the checkpoint keeps them
    assert layer.feed_forward.gate_kernel.dtype == mx.bfloat16       # the router as it is
    assert type(layer.attention.q_norm).__name__ == 'Norm'
    monkeypatch.setenv('QUANTEEZE_NON_EXPERT_BITS', 'off')
    whole = _load(checkpoint)
    x = mx.random.normal((1, 5, TINY['hidden_size'])).astype(mx.bfloat16)
    a, b = layer.attention.wqkv(x), whole.layers[1].attention.wqkv(x)
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    assert (mx.sqrt(mx.mean((a - b) ** 2)) / mx.sqrt(mx.mean(b ** 2))).item() < 0.02    # 8 bits: close to the original
    assert mx.all(mx.isfinite(model(IDS).logits)).item()


def test_the_embedding_read_from_the_ssd_is_not_quantized(checkpoint, monkeypatch):
    monkeypatch.setenv('QUANTEEZE_EMBED_SSD', 'on')
    model = _load(checkpoint)
    assert type(model.language_model.model.embed_tokens) is nn.Embedding
    assert getattr(model.language_model.output, 'bits', None) == 8


def test_the_float32_embedding_is_read_from_the_checkpoint(checkpoint, monkeypatch):
    monkeypatch.setenv('QUANTEEZE_NON_EXPERT_BITS', 'off')
    monkeypatch.setenv('QUANTEEZE_EMBED_SSD', 'on')
    model = _load(checkpoint)
    want = model(IDS).logits
    assert model.language_model.model.embed_tokens.weight.dtype == mx.float32
    assert embed_ssd.install(model, checkpoint) > 0
    assert isinstance(model.language_model.model.embed_tokens, embed_ssd.SSDTable)
    assert mx.array_equal(model(IDS).logits, want)


@pytest.mark.parametrize('raw, bits', [('auto', 8), ('8', 8), ('4', 4), ('off', None)])
def test_the_non_expert_bits_setting(monkeypatch, raw, bits):
    monkeypatch.setenv('QUANTEEZE_NON_EXPERT_BITS', raw)
    assert ergo_arch.non_expert_bits() == bits


def test_the_non_expert_bits_setting_is_checked(monkeypatch):
    monkeypatch.setenv('QUANTEEZE_NON_EXPERT_BITS', '6')
    with pytest.raises(ValueError):
        ergo_arch.non_expert_bits()


def _tokenizer_config(path, fields):
    (path / 'tokenizer_config.json').write_text(json.dumps({'response_template': {'fields': fields}}))


def test_thinking_marks_the_checkpoint_declares_are_used_until_the_model_goes(tmp_path):
    _tokenizer_config(tmp_path, {'reasoning_content': {'open': '<ctrl1>', 'close': '<ctrl2>'}, 'content': {}})
    env = {}
    assert thinking_marks.use(tmp_path, env) == ('<ctrl1>', '<ctrl2>')
    assert env == {'MLX_VLM_THINKING_START_TOKEN': '<ctrl1>', 'MLX_VLM_THINKING_END_TOKEN': '<ctrl2>'}
    thinking_marks.let_go()
    assert env == {}


def test_thinking_marks_set_by_hand_or_not_declared_are_left(tmp_path):
    _tokenizer_config(tmp_path, {'reasoning_content': {'open': '<ctrl1>', 'close': '<ctrl2>'}})
    env = {'MLX_VLM_THINKING_START_TOKEN': '<think>'}
    assert thinking_marks.use(tmp_path, env) is None and env == {'MLX_VLM_THINKING_START_TOKEN': '<think>'}
    thinking_marks.let_go()
    assert env == {'MLX_VLM_THINKING_START_TOKEN': '<think>'}
    _tokenizer_config(tmp_path, {'content': {}})
    assert thinking_marks.use(tmp_path, {}) is None
    assert thinking_marks.use(tmp_path / 'none', {}) is None
