# SPDX-License-Identifier: GPL-2.0-only OR LicenseRef-PolyForm-Shield-1.0.0
"""Qwen4 MoE (Qwen4-35B-A3B): its checkpoints, in each layout made of it, load into mlx-vlm's Qwen4-Exp
(quanteeze.vlm_models.qwen4_moe), bit for bit the model they were made from.  Tiny random models; no download.

- Qwen's own layout (unquantized: `model.language_model.`, `model.visual.`, the experts fused, the n-gram table in
  `shard_<n>`), as the checkpoint on the Hub stores it;
- mlx-vlm's (`language_model.`, `vision_tower.`, `shards.<n>`), as mlx-community's oQ builds store it;
- mlx-lm's (ml-explore/mlx-lm#2141: mlx-community's Qwen4-35B-A3B-4bit and the rest), made here as that port's
  sanitize makes it: `model.` names, the block inject's rows after the mix down's, a table a head, the 1 folded into
  the norms that add it, the patch embedding flattened -- unquantized and at 4 bits, with its vision tower and
  without (the -text builds).
"""
import json
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten

import quanteeze  # noqa: F401 -- mlx-vlm finds qwen4_moe
from quanteeze import arch, checkpoints, cuda_kernels, efforts, home, hyper, parallel

# n-gram rows 64 wide (Qwen4's: 128); the linear attention's heads of 32, the least mlx-vlm's Metal kernel of the delta
# rule takes (a model loaded is in eval mode and runs it)
TEXT = dict(
    model_type='qwen4_moe_text',
    hidden_size=64,
    num_hidden_layers=4,
    num_attention_heads=4,
    head_dim=16,
    num_key_value_heads=2,
    linear_num_value_heads=4,
    linear_num_key_heads=2,
    linear_key_head_dim=32,
    linear_value_head_dim=32,
    linear_conv_kernel_dim=4,
    num_experts=16,
    num_experts_per_tok=4,
    shared_expert_intermediate_size=32,
    moe_intermediate_size=32,
    rms_norm_eps=1e-6,
    vocab_size=128,
    max_position_embeddings=512,
    hc_count=4,
    hc_lowrank=8,
    ple_layer_ids=[2],
    ngram_size=3,
    heads_per_ngram=2,
    ngram_vocab_size_base=1000,
    make_ngram_vocab_size_divisible_by=8,
    split_ngram_parts=4,
    eos_token_id=1,
    indexer_n_heads=2,
    indexer_head_dim=16,
    indexer_budget=64,
    indexer_compress_ratio=4,
    ple_embed_dim=256,
    rope_parameters={'type': 'default', 'mrope_section': [1, 1, 0], 'rope_theta': 10000.0,
                     'partial_rotary_factor': 0.25},
)
VISION = dict(
    model_type='qwen4_moe_vision',
    depth=1,
    hidden_size=32,
    intermediate_size=64,
    num_heads=2,
    out_hidden_size=TEXT['hidden_size'],
    num_position_embeddings=16,
    patch_size=4,
    spatial_merge_size=2,
    temporal_patch_size=2,
    in_channels=3,
    deepstack_visual_indexes=[],
)
GROUP = 32
# The checkpoints are bf16; MLX on the CPU computes GatherMM (the experts) in float32 alone.
DTYPE = mx.float32 if mx.default_device() == mx.cpu else mx.bfloat16
FOLD = ('q_layernorm.weight', 'k_layernorm.weight', 'q_norm.weight', 'k_norm.weight', 'hc_norm.weight',
        'norm_key.weight', 'norm_query.weight', 'norm_conv.weight')


def _config(vision=True, quantized=False, model_type='qwen4_moe'):
    config = {
        'architectures': ['Qwen4MoeForConditionalGeneration'],
        'model_type': model_type,
        'text_config': dict(TEXT, model_type=f'{model_type}_text'),
        'eos_token_id': 1,
        'vision_config': dict(VISION, model_type=f'{model_type}_vision') if vision else None,
    }
    if quantized:
        config['quantization'] = config['quantization_config'] = {'group_size': GROUP, 'bits': 4, 'mode': 'affine'}
    return config


def _quantizable(path, module):
    """As mlx-community's builds: the projections, experts, n-gram tables, token embedding and head at 4 bits; the
    routers, the shared experts' gates and the vision tower as they are."""
    if not hasattr(module, 'to_quantized') or path.startswith('vision_tower'):
        return False
    if path.endswith('mlp.gate') or path.endswith('shared_expert_gate'):
        return False
    return module.weight.shape[-1] % GROUP == 0


def _reference(quantized=False):
    """Flash-Next's model (mlx-vlm's Qwen4-Exp) of Qwen4's tiny config, random, in DTYPE; its norms that add 1 at
    multiples of 1/64 in [-1/2, 1/2], so that 1 + w is one in bf16 too (mlx-lm folds it in) and comes back exactly."""
    from mlx_vlm.models import qwen4_exp
    mx.random.seed(3)
    model = qwen4_exp.Model(qwen4_exp.ModelConfig.from_dict(_config(model_type='qwen4_exp')))
    params = dict(tree_flatten(model.parameters()))
    model.load_weights([(k, v.astype(DTYPE) if mx.issubdtype(v.dtype, mx.floating) else v)
                        for k, v in params.items()])
    modules = dict(model.named_modules())
    for name in checkpoints.offset_norms(model):
        module = modules[name]
        module.weight = (mx.random.randint(-32, 33, module.weight.shape) / 64).astype(DTYPE)
    if quantized:
        nn.quantize(model, group_size=GROUP, bits=4, class_predicate=_quantizable)
    model.eval()                        # as mlx-vlm's load_model leaves a model: the same kernels as those loaded
    mx.eval(model.parameters())
    return model


def _mlx_vlm(model):
    return dict(tree_flatten(model.parameters()))


def _qwen(model):
    """Qwen's own layout (unquantized only)."""
    out = {}
    text = model.config.text_config
    src = _mlx_vlm(model)
    for k, v in src.items():
        if k.startswith('vision_tower.'):
            if k.endswith('patch_embed.proj.weight'):
                v = v.transpose(0, 4, 1, 2, 3)                  # mlx (O, T, H, W, C) -> torch (O, C, T, H, W)
            out['model.visual.' + k[len('vision_tower.'):]] = v
            continue
        if k.startswith('language_model.lm_head'):
            out[k[len('language_model.'):]] = v
            continue
        k = 'model.language_model.' + k[len('language_model.model.'):]
        if k.endswith('conv1d.weight'):
            v = v.transpose(0, 2, 1)                            # mlx (C, K, 1) -> torch (C, 1, K)
        if '.switch_mlp.' in k:
            base = k.split('.switch_mlp.')[0]
            if k.endswith('gate_proj.weight'):
                up = src['language_model.model.' + base[len('model.language_model.'):] + '.switch_mlp.up_proj.weight']
                out[base + '.experts.gate_up_proj'] = mx.concatenate([v, up], axis=-2)
            elif k.endswith('down_proj.weight'):
                out[base + '.experts.down_proj'] = v
            continue
        out[k.replace('.ngram_embedding.shards.', '.ngram_embedding.shard_')] = v
    assert text.hc_count > 1
    return out


def _mlx_lm(model):
    """mlx-lm's layout, as its port's sanitize writes it (mlx_lm/models/qwen4_exp/checkpoint.py)."""
    weights = _mlx_vlm(model)
    folded = set(checkpoints.offset_norms(model))
    assert {n.rsplit('.', 1)[-1] + '.weight' for n in folded} <= set(FOLD)
    out = {}
    for k, v in weights.items():
        if k.startswith('vision_tower.'):
            if k.endswith('patch_embed.proj.weight'):
                v = v.transpose(0, 4, 1, 2, 3).reshape(v.shape[0], -1)
            out['model.vision_tower.' + k[len('vision_tower.'):]] = v
            continue
        if '.ple_embedding.' in k and k.rsplit('.', 1)[-1] in ('layer_multipliers', 'ngram_heads_vocab_sizes',
                                                                 'ngram_heads_offsets'):
            continue
        name = k[len('language_model.'):]
        if k[:-len('.weight')] in folded:
            v = (1.0 + v).astype(v.dtype)
        out[name] = v
    for k in [k for k in out if '.block_inject_weight.' in k]:
        down = k.replace('.block_inject_weight.', '.input_mix_weight_down.')
        out[down] = mx.concatenate([out[down], out.pop(k)], axis=-2)
    for i, layer in enumerate(model.language_model.model.layers):
        ple = getattr(layer, 'ple', None)
        if ple is None:
            continue
        p = f'model.layers.{i}.ple.ple_embedding.ngram_embedding.'
        sizes = ple.ple_embedding.ngram_heads_vocab_sizes.tolist()
        n = len(ple.ple_embedding.ngram_embedding.shards)
        for part in ('weight', 'scales', 'biases'):
            if f'{p}shards.0.{part}' not in out:
                continue
            table = mx.concatenate([out.pop(f'{p}shards.{s}.{part}') for s in range(n)])
            start = 0
            for h, size in enumerate(sizes):
                out[f'{p}{h}.{part}'] = table[start:start + size]
                start += size
    return out


def _write(path, weights, config):
    path.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(path / 'model.safetensors'), weights)
    (path / 'model.safetensors.index.json').write_text(json.dumps(
        {'metadata': {}, 'weight_map': {k: 'model.safetensors' for k in weights}}))
    (path / 'config.json').write_text(json.dumps(config))
    return path


def _load(path):
    from mlx_vlm.utils import load_model
    model = load_model(path)
    mx.eval(model.parameters())
    return model


def _logits(model, tokens):
    lm = model.language_model
    full = lm(tokens).logits
    cache = lm.make_cache()
    prefill = lm(tokens[:, :-1], cache=cache).logits
    decode = lm(tokens[:, -1:], cache=cache).logits
    mx.eval(full, prefill, decode)
    return full, prefill, decode


TOKENS = mx.array([[5, 9, 1, 17, 17, 33, 2, 9, 5, 64, 100, 3]])


def _same_model(got, ref, tables=True):
    """The parameters equal bit for bit (the n-gram tables too where `tables`, laid out alike), and the logits."""
    a, b = _mlx_vlm(got), _mlx_vlm(ref)
    if not tables:
        a = {k: v for k, v in a.items() if '.ngram_embedding.' not in k}
        b = {k: v for k, v in b.items() if '.ngram_embedding.' not in k}
    assert sorted(a) == sorted(b)
    differ = [k for k in a if a[k].dtype != b[k].dtype or not mx.array_equal(a[k], b[k]).item()]
    assert not differ, differ[:5]
    assert all(mx.array_equal(x, y).item() for x, y in zip(_logits(got, TOKENS), _logits(ref, TOKENS)))


def test_the_model_type_is_mlx_vlms_qwen4_exp_under_qwen4s_name():
    from mlx_vlm.models import qwen4_exp, qwen4_moe
    from mlx_vlm.utils import get_model_and_args
    module, kind = get_model_and_args(_config())
    assert module is qwen4_moe and kind == 'qwen4_moe'
    assert issubclass(qwen4_moe.Model, qwen4_exp.Model) and qwen4_moe.LanguageModel is qwen4_exp.LanguageModel
    config = qwen4_moe.ModelConfig.from_dict(_config())
    assert config.vision_config.model_type == 'qwen4_exp_vision'
    layers = dict(TEXT, layer_types=['linear_attention'] * 3 + ['indexed_attention'])
    assert qwen4_moe.TextConfig(**layers).layer_types[-1] == 'qwen_sparse_attention'


@pytest.mark.parametrize('layout', ['qwen', 'mlx_vlm'])
def test_qwens_and_mlx_vlms_layouts_load_as_flash_nexts(tmp_path, layout):
    ref = _reference()
    weights = _qwen(ref) if layout == 'qwen' else _mlx_vlm(ref)
    _same_model(_load(_write(tmp_path / layout, weights, _config())), ref)


@pytest.mark.parametrize('quantized', [False, True], ids=['bf16', '4bit'])
@pytest.mark.parametrize('vision', [True, False], ids=['images', 'text'])
def test_mlx_lms_layout_loads_as_the_model_it_was_made_from(tmp_path, quantized, vision):
    ref = _reference(quantized=quantized)
    weights = _mlx_lm(ref)
    if not vision:
        weights = {k: v for k, v in weights.items() if not k.startswith('model.vision_tower.')}
    got = _load(_write(tmp_path / 'm', weights, _config(vision, quantized)))
    if not vision:
        assert got.vision_tower is None
        ref.vision_tower = None
    _same_model(got, ref, tables=False)
    # the n-gram table: a shard a head and the padding, rows where mlx-vlm's equal shards hold them
    ple = ref.language_model.model.layers[1].ple.ple_embedding
    own, theirs = got.language_model.model.layers[1].ple.ple_embedding.ngram_embedding, ple.ngram_embedding
    assert own.shard_offsets[-1] == theirs.shard_offsets[-1]
    assert list(own.shard_sizes[:-1]) == ple.ngram_heads_vocab_sizes.tolist()
    rows = mx.array([0, 1, theirs.shard_offsets[1] + 3, own.shard_offsets[2] - 1, own.shard_offsets[-2] - 1])
    assert mx.array_equal(own(rows), theirs(rows)).item()


@pytest.mark.parametrize('rows', [False, True], ids=['ranges', 'rows'])
def test_an_mlx_lm_checkpoints_table_is_read_from_the_ssd_as_held(tmp_path, rows):
    """quanteeze.ple_store's view of an mlx-lm checkpoint: a table a head found as the table's shards, the padding
    counted, and the model read from it gives the logits of the one that holds it."""
    from quanteeze import ple_store
    ref = _reference(quantized=True)
    model = _write(tmp_path / 'model', _mlx_lm(ref), _config(quantized=True))
    m = ple_store.prepare(model, tmp_path / 'view', rows=rows)
    table = ref.language_model.model.layers[1].ple.ple_embedding.ngram_embedding
    assert m['row_count'] == table.shard_offsets[-1]
    assert m['quantization'] == {'bits': 4, 'group_size': GROUP, 'mode': 'affine'}
    got = _load(tmp_path / 'view')
    assert type(got.language_model.model.layers[1].ple.ple_embedding.ngram_embedding).__name__ == \
        'QuantizedMMapNGramEmbedding'
    assert all(mx.array_equal(x, y).item() for x, y in zip(_logits(got, TOKENS), _logits(ref, TOKENS)))


def test_an_mlx_lm_checkpoint_whose_tables_span_shards_is_read_from_the_ssd(tmp_path):
    """mlx-community's Qwen4-35B-A3B-4bit holds its n-gram tables across three shards, the middle one of tables alone.
    quanteeze.ple_store's view leaves that shard out; the head tables left in the other two are the SSD's to serve,
    not a model missing heads, and the model read from the view gives the logits of the one that holds them."""
    from quanteeze import ple_store
    ref = _reference(quantized=True)
    weights = _mlx_lm(ref)
    table = 'model.layers.1.ple.ple_embedding.ngram_embedding.'

    def of(heads):
        return [k for k in weights if k.startswith(table) and int(k[len(table):].split('.')[0]) in heads]

    heads = sorted({int(k[len(table):].split('.')[0]) for k in weights if k.startswith(table)})
    assert len(heads) >= 3
    rest = sorted(k for k in weights if not k.startswith(table))
    half = len(rest) // 2
    files = {'model-00001-of-00003.safetensors': rest[:half] + of(heads[:1]),
             'model-00002-of-00003.safetensors': of(heads[1:-1]),
             'model-00003-of-00003.safetensors': rest[half:] + of(heads[-1:])}
    path = tmp_path / 'model'
    path.mkdir()
    for name, keys in files.items():
        mx.save_safetensors(str(path / name), {k: weights[k] for k in keys})
    (path / 'model.safetensors.index.json').write_text(json.dumps(
        {'metadata': {}, 'weight_map': {k: name for name, keys in files.items() for k in keys}}))
    (path / 'config.json').write_text(json.dumps(_config(quantized=True)))
    ple_store.prepare(path, tmp_path / 'view')
    assert not (tmp_path / 'view' / 'model-00002-of-00003.safetensors').exists()
    got = _load(tmp_path / 'view')
    assert all(mx.array_equal(x, y).item() for x, y in zip(_logits(got, TOKENS), _logits(ref, TOKENS)))


def test_an_mlx_lm_checkpoints_names_and_shapes_are_known():
    """The names the tests write as mlx-lm's are those of mlx-community's Qwen4-35B-A3B-4bit, so the layout
    undone is the one the Hub's builds have."""
    names = set(_mlx_lm(_reference(quantized=True)))
    for name in ('model.embed_tokens.scales', 'model.hyper_connection_mixer.input_mix_weight_down.weight',
                 'model.layers.1.attn_hyper_connection.input_mix_weight_down.scales',
                 'model.layers.1.ple.ple_embedding.ngram_embedding.0.biases', 'model.layers.1.ple.value_proj.weight',
                 'model.layers.3.self_attn.indexer.index_qk_proj.weight',
                 'model.layers.0.mlp.switch_mlp.up_proj.scales',
                 'model.vision_tower.patch_embed.proj.weight', 'model.vision_tower.merger.linear_fc1.weight',
                 'lm_head.weight'):
        assert name in names, name


def test_qwen4_is_served_as_flash_next_its_reasoning_efforts_its_own(tmp_path):
    known = arch.get('qwen4_moe')
    assert known.hooks == arch.get('qwen4_exp').hooks
    assert arch.flash_next('qwen4_moe') and arch.flash_next('qwen4_exp') and not arch.flash_next('qwen3_5_moe')
    assert parallel._ADAPTERS['qwen4_moe'] is parallel._ADAPTERS['qwen4_exp']
    ckpt = tmp_path / 'q4'
    ckpt.mkdir()
    (ckpt / 'config.json').write_text(json.dumps({
        'model_type': 'qwen4_moe',
        'text_config': {'model_type': 'qwen4_moe_text', 'num_hidden_layers': 4, 'num_experts': 16,
                        'num_experts_per_tok': 4},
    }))
    assert home.model_info(ckpt)['kv_bits'] == 'flash'
    try:
        readings = efforts.use_model('qwen4_moe')
        assert readings == {'medium': 'high', 'minimal': 'low'}     # Qwen4's template: xhigh, high, low, off
    finally:
        efforts.use_model(None)


def test_a_loaded_qwen4_takes_flash_nexts_hooks_bit_for_bit(tmp_path):
    """An mlx-lm checkpoint loaded, resolved as Qwen4 and hooked with Flash-Next's hooks (the server's way): its
    blocks installed, full, prefill and decode logits bit for bit the stock model's."""
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpSparseMoeBlock
    got = _load(_write(tmp_path / 'm', _mlx_lm(_reference(quantized=True)), _config(quantized=True)))
    known = arch.resolve(got)
    assert known is arch.get('qwen4_moe')
    stock = _logits(got, TOKENS)
    blocks = known.install(got)
    assert sorted(blocks) == [0, 1, 2, 3] and all(type(b) is Qwen4ExpSparseMoeBlock for b in blocks.values())
    assert all(mx.array_equal(x, y).item() for x, y in zip(_logits(got, TOKENS), stock))


def test_a_picture_is_put_in_qwen4s_prompt_as_in_flash_nexts():
    """mlx-vlm formats a model's messages by its type: Qwen4's is given Flash-Next's (quanteeze.PROMPT_AS), not
    taken as text alone with its pictures dropped."""
    from mlx_vlm import prompt_utils
    assert prompt_utils.MODEL_CONFIG['qwen4_moe'] == prompt_utils.MODEL_CONFIG['qwen4_exp']
    message = prompt_utils.get_message_json('qwen4_moe', 'what is in it?', num_images=1)
    assert message == prompt_utils.get_message_json('qwen4_exp', 'what is in it?', num_images=1)
    assert any(part.get('type') == 'image' for part in message['content'])


def test_a_quantized_patch_embedding_of_mlx_lms_layout_is_refused_by_name():
    """mlx-lm flattens the patch embedding to a Linear; one quantized cannot be made mlx-vlm's Conv3d again, and is
    refused saying so -- its scales looked for under the checkpoint's own name (not the renamed one, never there)."""
    from quanteeze.vlm_models.qwen4_moe import qwen4_moe
    model = SimpleNamespace(config=SimpleNamespace(text_config=SimpleNamespace(hc_lowrank=8, hc_count=4)))
    name = 'model.vision_tower.patch_embed.proj'
    weights = {
        f'{name}.weight': mx.zeros((32, 12), dtype=mx.uint32),
        f'{name}.scales': mx.zeros((32, 3)),
        f'{name}.biases': mx.zeros((32, 3)),
    }
    with pytest.raises(ValueError, match='quantized patch embedding'):
        qwen4_moe.from_mlx_lm(model, weights)


def _quantized_linear(out_features, in_features, seed, bits=4, group_size=32):
    mx.random.seed(seed)
    mod = nn.Linear(in_features, out_features, bias=False)
    mod.weight = (mx.random.normal((out_features, in_features)) * 0.2).astype(mx.bfloat16)
    qmod = nn.QuantizedLinear.from_linear(mod, group_size=group_size, bits=bits)
    mx.eval(qmod.parameters())
    return qmod


@pytest.mark.skipif(not (mx.metal.is_available() or cuda_kernels.available()), reason='GPU kernel required')
def test_hyper_kernels_at_qwen4_width():
    """`hyper.project`, `hyper.up_mix`, and Metal `hyper.project_rows` match `_qwen4_hyper_pointwise(4, 2048)`
    bit-for-bit at Qwen4-35B-A3B's dimensions (HC=4, D=2048, LOW=256)."""
    from mlx_vlm.models.qwen4_exp.language import _qwen4_hyper_pointwise
    hc, d, low = 4, 2048, 256
    activate, mix_streams, injection_gate = _qwen4_hyper_pointwise(hc, d)

    down = _quantized_linear(low, hc * d, seed=11)
    inject = _quantized_linear(hc, hc * d, seed=12)
    up = _quantized_linear(hc * d, low, seed=13)

    mx.random.seed(14)
    x = (mx.random.normal((1, 1, hc * d)) * 0.25).astype(mx.bfloat16)
    assert hyper.projectable(down, inject, x)
    got_low, got_inj = hyper.project(down, inject, x, hc)
    want_low, want_inj = activate(down(x)), injection_gate(inject(x))
    mx.eval(got_low, got_inj, want_low, want_inj)
    assert mx.array_equal(got_low, want_low).item()
    assert mx.array_equal(got_inj, want_inj).item()

    mx.random.seed(15)
    low_in = (mx.random.normal((1, 1, low)) * 0.25).astype(mx.bfloat16)
    normed = (mx.random.normal((1, 1, hc * d)) * 0.15).astype(mx.bfloat16)
    up_out = up(low_in)
    want_mix = mix_streams(up_out, normed)
    if hyper.up_mixable(up, low_in, hc):
        got_mix = hyper.up_mix(up, low_in, normed, hc, d)
    else:
        got_mix = hyper.mix(up_out, normed, hc, d)
    mx.eval(got_mix, want_mix)
    assert mx.array_equal(got_mix, want_mix).item()

    if mx.metal.is_available() and not cuda_kernels.available():
        mx.random.seed(16)
        x_rows = (mx.random.normal((1, 3, hc * d)) * 0.25).astype(mx.bfloat16)
        low_rows, inj_rows = hyper.project_rows(down, inject, x_rows, hc)
        each = [hyper.project(down, inject, x_rows[:, i:i + 1], hc) for i in range(3)]
        low_each = mx.concatenate([e[0] for e in each], axis=1)
        inj_each = mx.concatenate([e[1] for e in each], axis=1)
        mx.eval(low_rows, inj_rows, low_each, inj_each)
        assert mx.array_equal(low_rows, low_each).item()
        assert mx.array_equal(inj_rows, inj_each).item()
