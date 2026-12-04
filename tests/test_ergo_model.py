"""quanteeze.vlm_models.ergo: Amazon Ergo for mlx-vlm -- found by mlx-vlm's load as `mlx_vlm.models.ergo`, its layers
attending as configured, the whole prompt and cached steps the same past the local window, the published layout
(names, MXFP4 experts as uint8 with their scales, the shared expert stored [in, out]) read as its own, and the
residual gate's mixing weight exact where the gate is near 1."""
import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten, tree_unflatten

import quanteeze  # noqa: F401 -- gives mlx-vlm the model
from mlx_vlm.utils import get_model_and_args

TINY = dict(model_type='ergo', vocab_size=512, hidden_size=128, num_hidden_layers=8, num_attention_heads=4,
            num_key_value_heads=2, first_dense_intermediate_size=256, num_dense_blocks=1, moe_intermediate_size=64,
            shared_intermediate_size=128, num_experts=16, num_experts_per_tok=4, local_attention_window=8,
            global_attention_every_n_layers=4, rms_norm_eps=1e-6, rope_theta=10000.0)
IDS = mx.array([[2, 17, 300, 41, 5, 99, 260, 7, 8, 11, 400, 13, 77, 3, 501, 250, 19, 21, 33, 44]])


def _arch():
    arch, model_type = get_model_and_args({'model_type': 'ergo'})
    assert model_type == 'ergo'
    return arch


def _mxfp4(model):
    """The routed experts as the checkpoint keeps them: MXFP4 (MLX's CPU computes unquantized gathers in float32
    only)."""
    nn.quantize(model, group_size=32, bits=4, mode='mxfp4',
                class_predicate=lambda p, m: hasattr(m, 'to_quantized') and 'switch_mlp' in p)


def _weights(model, seed=0):
    """Random weights for `model`'s tree, as the checkpoint's dtypes are (the embedding float32, projections bf16)."""
    mx.random.seed(seed)
    out = {}
    for k, v in tree_flatten(model.parameters()):
        if k.endswith(('_residual.scale', 'router_bias')):
            out[k] = mx.random.normal(v.shape) * 0.5
        elif 'norm' in k:
            out[k] = (1 + mx.random.normal(v.shape) * 0.2).astype(v.dtype)
        elif 'embed_tokens' in k:
            out[k] = mx.random.normal(v.shape) * 0.05
        else:
            out[k] = (mx.random.normal(v.shape) * 0.05).astype(mx.bfloat16)
    return out


def _published(weights):
    """The published layout of a tree's float weights: Amazon's names, MXFP4 experts as uint8 and their scales, the
    shared expert [in, out]."""
    pub = {}
    for k, v in weights.items():
        k = k[len('language_model.'):]
        if k in ('model.embed_tokens.weight', 'model.norm.weight', 'output.weight'):
            pub[{'model.embed_tokens.weight': 'tok_embeddings.weight', 'model.norm.weight': 'norm.weight'}.get(k, k)] = v
            continue
        k = k[len('model.'):]
        head, sep, leaf = k.partition('.feed_forward.')
        if sep and leaf.startswith('switch_mlp.'):
            proj = leaf.split('.')[1]
            wq, scales = mx.quantize(v.astype(mx.float32), group_size=32, bits=4, mode='mxfp4')
            pub[f'{head}.feed_forward.{proj}'] = wq.view(mx.uint8)
            pub[f'{head}.feed_forward.{proj}_scale'] = scales
        elif sep and leaf.startswith('shared.shared_'):
            pub[f'{head}.feed_forward.{leaf[len("shared."):-len(".weight")]}'] = v.T
        elif sep and leaf == 'shared.output_norm.weight':
            pub[f'{head}.feed_forward.shared_expert_output_norm.scale'] = v
        elif sep and leaf == 'expert_output_norm':
            pub[f'{head}.feed_forward.expert_output_norm.scale'] = v
        else:
            pub[k] = v
    return pub


def _model(seed=0, **more):
    arch = _arch()
    model = arch.Model(arch.ModelConfig.from_dict(dict(TINY, **more)))
    weights = _weights(model, seed)
    _mxfp4(model)
    model.load_weights(list(model.sanitize(_published(weights)).items()), strict=True)
    mx.eval(model.parameters())
    return model


def test_mlx_vlm_finds_it():
    assert _arch().__name__ == 'quanteeze.vlm_models.ergo'


def test_layers_attend_as_configured():
    arch = _arch()
    model = arch.Model(arch.ModelConfig.from_dict(dict(TINY)))
    assert [layer.attention.local for layer in model.layers] == [True, True, True, False] * 2
    assert type(model.layers[0].feed_forward).__name__ == 'Dense'
    assert all(type(layer.feed_forward).__name__ == 'MoE' for layer in model.layers[1:])
    with pytest.raises(ValueError):
        arch.ModelConfig.from_dict(dict(TINY, moe_routing_method='softmax_topk'))


@pytest.mark.parametrize('scale', [None, 2.0])
def test_the_whole_prompt_and_cached_steps_agree_past_the_window(scale):
    model = _model(global_attention_scale=scale)
    whole = model(IDS).logits
    cache = model.make_cache()
    steps = [model(IDS[:, :6], cache=cache).logits]
    for i in range(6, IDS.shape[1]):
        steps.append(model(IDS[:, i:i + 1], cache=cache).logits)
    assert IDS.shape[1] > 2 * TINY['local_attention_window']
    stepped = mx.concatenate(steps, axis=1)
    mx.eval(whole, stepped)
    peak = float(mx.abs(whole).max())
    assert float(mx.abs(whole - stepped).max()) <= 0.02 * peak
    assert bool((mx.argmax(whole, -1) == mx.argmax(stepped, -1)).all().item())


def test_the_published_layout_is_read_as_the_model_s_own():
    arch = _arch()
    model = arch.Model(arch.ModelConfig.from_dict(dict(TINY)))
    weights = _weights(model)
    _mxfp4(model)
    pub = _published(weights)
    named = model.sanitize(dict(pub))
    own = dict(tree_flatten(model.parameters()))
    assert set(named) == set(own)                                  # every tensor of the tree, nothing else
    assert all(named[k].shape == own[k].shape for k in own)         # (dtypes the checkpoint's: bf16, float32)
    k = 'language_model.model.layers.3.feed_forward.shared.shared_up_proj.weight'
    assert mx.array_equal(named[k], weights[k])                    # stored [in, out]: transposed back
    w = 'language_model.model.layers.3.feed_forward.switch_mlp.up_proj'
    assert named[w + '.weight'].dtype == mx.uint32                 # the uint8 blocks as MLX's words, bytes the same
    assert mx.array_equal(named[w + '.weight'].view(mx.uint8), pub['layers.3.feed_forward.up_proj'])
    back = mx.dequantize(named[w + '.weight'], named[w + '.scales'], group_size=32, bits=4, mode='mxfp4')
    wq, sc = mx.quantize(weights[w + '.weight'].astype(mx.float32), group_size=32, bits=4, mode='mxfp4')
    assert mx.array_equal(back, mx.dequantize(wq, sc, group_size=32, bits=4, mode='mxfp4'))


def test_the_residual_gate_mixes_as_described_and_stays_exact_near_one():
    """g * branch + keep * stream with g = sigmoid(w) and g^2 + keep^2 = 1, against the definition in float64."""
    import numpy as np
    from quanteeze.vlm_models.ergo import Mix
    w64 = np.array([-20.0, -5.0, -0.5, 0.0, 0.5, 5.0, 10.0, 15.0, 20.0])
    g64 = 1.0 / (1.0 + np.exp(-w64))
    keep64 = np.sqrt((1.0 + g64) / (1.0 + np.exp(w64)))          # sqrt(1 - g^2): (1 - g) = 1 / (1 + e^w)
    assert np.allclose(g64 ** 2 + keep64 ** 2, 1.0, rtol=0, atol=1e-15)
    mix = Mix(w64.size)
    mix.scale = mx.array(w64.astype(np.float32))
    branch, stream = 3.0 * np.ones_like(w64), 2.0 * np.ones_like(w64)
    want = g64 * branch + keep64 * stream
    got = np.array(mix(mx.array(branch.astype(np.float32)), mx.array(stream.astype(np.float32))), np.float64)
    assert np.allclose(got, want, rtol=1e-6, atol=0)
    kept = np.array(mix(mx.zeros((w64.size,)), mx.array(stream.astype(np.float32))), np.float64) / 2.0
    assert np.allclose(kept, keep64, rtol=1e-6, atol=0)                # e^-10 kept, not cancelled to 0
