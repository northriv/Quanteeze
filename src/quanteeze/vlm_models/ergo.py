# SPDX-License-Identifier: GPL-2.0-only OR LicenseRef-PolyForm-Shield-1.0.0
"""Amazon Ergo for mlx-vlm, written for Quanteeze from the checkpoint's `config.json`, its tensors' names and shapes,
and the model's computation as described below.

The computation, a decoder layer at a time:

- The residual stream is float32 (the token embedding table is float32).  Each branch (attention, then the MLP or the
  MoE block) takes the stream normalized and rounded to bfloat16, and its output, normalized in float32, is mixed back
  in by a learned per-dimension gate `w`: with `g = sigmoid(w)`, `stream = g * branch + sqrt(1 - g^2) * stream`
  (`1 - g` taken as `sigmoid(-w)`, which loses nothing where `g` is near 1).
- Every RMSNorm computes in float32 with a float32 weight and returns the input's dtype; epsilon `rms_norm_eps`.
- Attention: one projection gives the queries, keys and values (`num_attention_heads`, `num_key_value_heads` and the
  same again, `head_dim` each); queries and keys get an RMSNorm over each head.  Every `global_attention_every_n_layers`
  -th layer attends to the whole context with no position embedding, its queries and keys scaled by
  `sqrt(global_attention_scale)` where the config gives one; the others attend to the last `local_attention_window`
  tokens (the token itself among them) with rotary embeddings on interleaved pairs, base `rope_theta`.
- The first `num_dense_blocks` layers have a dense MLP (`first_dense_intermediate_size`); the others an MoE block.
  Every MLP is up, relu squared, down: no gate projection.
- The MoE block: router logits in float32 of bfloat16 operands, sigmoid scores; the `num_experts_per_tok` experts of
  the highest score plus a correction bias; their scores normalized to sum 1, times `moe_routed_scaling_factor`,
  rounded to bfloat16.  Each chosen expert's output is RMS-normalized in float32 and multiplied by that expert's own
  norm weight, rounded to bfloat16, then weighed in float32, summed and rounded to bfloat16.  A shared expert, with an
  RMSNorm on its output, is added.
- The vocabulary logits are the final norm's output, rounded to bfloat16, through the bfloat16 output head.

The published checkpoints are read as they are stored (`sanitize`): the routed experts' MXFP4 blocks are uint8 (two
values a byte, the first in the low half) with E8M0 scales, one to 32 values, viewed as MLX's uint32 words; the shared
expert's projections are stored [in, out] and transposed to MLX's [out, in]; the router's kernel stays [in, out].
"""
import math
from dataclasses import dataclass
from typing import List, Optional, Union

import mlx.core as mx
import mlx.nn as nn

from mlx_vlm.models.base import (BaseModelConfig, LanguageModelOutput, create_attention_mask,
                                 scaled_dot_product_attention)
from mlx_vlm.models.cache import KVCache, RotatingKVCache
from mlx_vlm.models.switch_layers import SwitchLinear

COMPUTE = mx.bfloat16                   # what every branch computes in (the checkpoint's projections' dtype)
STREAM = mx.float32                     # the residual stream


@dataclass
class ModelConfig(BaseModelConfig):
    """What this model reads of the checkpoint's `config.json` (flat: no `text_config`), the published model's values
    by default."""
    # the model as a whole
    model_type: str = 'ergo'
    vocab_size: int = 262144
    hidden_size: int = 8192
    num_hidden_layers: int = 64
    rms_norm_eps: float = 1e-12
    tie_word_embeddings: bool = False
    eos_token_id: Optional[Union[int, List[int]]] = 1
    max_position_embeddings: int = 1048576
    # attention
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: Optional[int] = None                  # None: hidden_size / num_attention_heads
    rope_theta: float = 1.0e6
    local_attention_window: int = 512
    global_attention_every_n_layers: int = 4
    global_attention_scale: Optional[float] = None
    layer_types: Optional[List[str]] = None         # as the config lists them, where it does (see attends_locally)
    # the MLPs and the MoE blocks
    num_dense_blocks: int = 1
    first_dense_intermediate_size: int = 32768
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 4096
    shared_intermediate_size: int = 8192
    moe_routed_scaling_factor: float = math.sqrt(8)
    moe_routing_method: str = 'sigmoid_topk'
    moe_expert_output_rms_norm: bool = True

    def __post_init__(self):
        if self.moe_routing_method != 'sigmoid_topk' or not self.moe_expert_output_rms_norm:
            raise ValueError(f'Ergo: routing {self.moe_routing_method!r} with expert output norm '
                             f'{self.moe_expert_output_rms_norm} is not supported')


def per_head(config):
    """The size of an attention head."""
    return config.head_dim or config.hidden_size // config.num_attention_heads


def attends_locally(config, layer):
    """Whether decoder layer `layer` attends to the local window (with rotary embeddings) rather than the whole
    context: as the config's `layer_types` says where it lists them, else every `global_attention_every_n_layers`-th
    layer is the whole context's."""
    if config.layer_types:
        return config.layer_types[layer] != 'full_attention'
    return (layer + 1) % config.global_attention_every_n_layers != 0


def _rms(x, weight, eps):
    """RMSNorm in float32 (`weight` may be None), as float32."""
    return mx.fast.rms_norm(x.astype(STREAM), None if weight is None else weight.astype(STREAM), eps)


class Norm(nn.Module):
    """An RMSNorm in float32, returning the input's dtype."""

    def __init__(self, dims, eps):
        super().__init__()
        self.weight = mx.ones((dims,), dtype=STREAM)
        self.eps = eps

    def __call__(self, x):
        return _rms(x, self.weight, self.eps).astype(x.dtype)


class Mix(nn.Module):
    """A branch mixed into the residual stream by a learned gate per dimension (`scale`): g * branch +
    sqrt((1 + g) * (1 - g)) * stream, g = sigmoid(scale), in float32 -- 1 - g as sigmoid(-scale), not by subtraction."""

    def __init__(self, dims):
        super().__init__()
        self.scale = mx.zeros((dims,), dtype=STREAM)

    def __call__(self, branch, stream):
        w = self.scale.astype(STREAM)
        g = mx.sigmoid(w)
        return g * branch + mx.sqrt((1.0 + g) * mx.sigmoid(-w)) * stream


def _squared_relu(x):
    return mx.square(nn.relu(x))


class Attention(nn.Module):
    def __init__(self, config, layer):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = (config.num_attention_heads, config.num_key_value_heads,
                                                    per_head(config))
        self.local = attends_locally(config, layer)
        hd = self.head_dim
        self.wqkv = nn.Linear(config.hidden_size, (self.heads + 2 * self.kv_heads) * hd, bias=False)
        self.wo = nn.Linear(self.heads * hd, config.hidden_size, bias=False)
        self.q_norm = Norm(hd, config.rms_norm_eps)
        self.k_norm = Norm(hd, config.rms_norm_eps)
        self.theta = config.rope_theta
        scale = config.global_attention_scale
        self.global_scale = None if self.local or scale is None else float(scale) ** 0.5

    def __call__(self, x, mask=None, cache=None):
        batch, length, _ = x.shape
        q, k, v = mx.split(self.wqkv(x).reshape(batch, length, -1, self.head_dim),
                           [self.heads, self.heads + self.kv_heads], axis=2)
        q = self.q_norm(q).swapaxes(1, 2)
        k = self.k_norm(k).swapaxes(1, 2)
        v = v.swapaxes(1, 2)
        if self.local:
            at = 0 if cache is None else cache.offset
            q = mx.fast.rope(q, self.head_dim, traditional=True, base=self.theta, scale=1.0, offset=at)
            k = mx.fast.rope(k, self.head_dim, traditional=True, base=self.theta, scale=1.0, offset=at)
        elif self.global_scale is not None:
            s = mx.array(self.global_scale, dtype=q.dtype)
            q, k = q * s, k * s
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        out = scaled_dot_product_attention(q, k, v, cache=cache, scale=self.head_dim ** -0.5, mask=mask)
        return self.wo(out.swapaxes(1, 2).reshape(batch, length, -1))


class Dense(nn.Module):
    """up, relu squared, down."""

    def __init__(self, dims, inner):
        super().__init__()
        self.up = nn.Linear(dims, inner, bias=False)
        self.down = nn.Linear(inner, dims, bias=False)

    def __call__(self, x):
        return self.down(_squared_relu(self.up(x)))


def experts_activation(up, gate=None):
    """The routed experts' activation, called as a gated one is (`up`, `gate`): relu(up) squared; Ergo has no gate."""
    return _squared_relu(up)


class Experts(nn.Module):
    """The routed experts: up and down over the chosen ones, as mlx-vlm's SwitchGLU is called `(x, indices)` and
    without its gate: `[..., k, dims]`."""

    def __init__(self, dims, inner, count):
        super().__init__()
        self.up_proj = SwitchLinear(dims, inner, count, bias=False)
        self.down_proj = SwitchLinear(inner, dims, count, bias=False)
        self.activation = experts_activation

    def __call__(self, x, indices):
        x = mx.expand_dims(x, (-2, -3))
        return self.down_proj(self.activation(self.up_proj(x, indices)), indices).squeeze(-2)


class SharedExpert(nn.Module):
    def __init__(self, dims, inner, eps):
        super().__init__()
        self.shared_up_proj = nn.Linear(dims, inner, bias=False)
        self.shared_down_proj = nn.Linear(inner, dims, bias=False)
        self.output_norm = Norm(dims, eps)

    def __call__(self, x):
        return self.output_norm(self.shared_down_proj(_squared_relu(self.shared_up_proj(x))))


class MoE(nn.Module):
    """The router (`gate_kernel` [dims, experts] and `router_bias`), the routed experts (`switch_mlp`) with their
    output norms (`expert_output_norm` [experts, dims]) and the shared expert."""

    def __init__(self, config):
        super().__init__()
        e, d = config.num_experts, config.hidden_size
        self.gate_kernel = mx.zeros((d, e), dtype=COMPUTE)
        self.router_bias = mx.zeros((e,), dtype=STREAM)
        self.expert_output_norm = mx.ones((e, d), dtype=STREAM)
        self.switch_mlp = Experts(d, config.moe_intermediate_size, e)
        self.shared = SharedExpert(d, config.shared_intermediate_size, config.rms_norm_eps)
        self.top_k, self.scaling, self.eps = config.num_experts_per_tok, config.moe_routed_scaling_factor, \
            config.rms_norm_eps

    def logits(self, x):
        """The router's float32 logits of bfloat16 operands."""
        return x.astype(COMPUTE).astype(STREAM) @ self.gate_kernel.astype(COMPUTE).astype(STREAM)

    def route(self, logits, dtype):
        """(the chosen experts [..., k], their weights [..., k] as float32 of `dtype`'s values)."""
        scores = mx.sigmoid(logits)
        biased = scores + self.router_bias.astype(STREAM)
        chosen = mx.argpartition(-biased, kth=self.top_k - 1, axis=-1)[..., :self.top_k]
        picked = mx.take_along_axis(scores, chosen, axis=-1)
        weights = picked / (picked.sum(axis=-1, keepdims=True) + 1e-20) * self.scaling
        return chosen, weights.astype(dtype).astype(STREAM)

    def combine(self, outputs, chosen, weights, dtype):
        """The chosen experts' outputs [..., k, dims] each normalized by its own weight, weighed and summed."""
        normed = (_rms(outputs, None, self.eps) * self.expert_output_norm[chosen].astype(STREAM)).astype(dtype)
        return (normed.astype(STREAM) * weights[..., None]).sum(axis=-2).astype(dtype)

    def __call__(self, x):
        chosen, weights = self.route(self.logits(x), x.dtype)
        return self.combine(self.switch_mlp(x, chosen), chosen, weights, x.dtype) + self.shared(x)


class Layer(nn.Module):
    def __init__(self, config, layer):
        super().__init__()
        d, eps = config.hidden_size, config.rms_norm_eps
        self.attention = Attention(config, layer)
        self.feed_forward = (Dense(d, config.first_dense_intermediate_size) if layer < config.num_dense_blocks
                             else MoE(config))
        self.attention_norm = Norm(d, eps)
        self.post_attention_norm = Norm(d, eps)
        self.ffn_norm = Norm(d, eps)
        self.post_ffn_norm = Norm(d, eps)
        self.post_attention_residual = Mix(d)
        self.post_ffn_residual = Mix(d)

    def __call__(self, h, mask=None, cache=None):
        a = self.attention(self.attention_norm(h).astype(COMPUTE), mask, cache)
        h = self.post_attention_residual(self.post_attention_norm(a.astype(STREAM)), h)
        f = self.feed_forward(self.ffn_norm(h).astype(COMPUTE))
        return self.post_ffn_residual(self.post_ffn_norm(f.astype(STREAM)), h)


class Backbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [Layer(config, i) for i in range(config.num_hidden_layers)]
        self.norm = Norm(config.hidden_size, config.rms_norm_eps)

    def __call__(self, inputs, cache=None, inputs_embeds=None):
        h = (self.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds).astype(STREAM)
        cache = cache or [None] * len(self.layers)
        window = self.config.local_attention_window
        masks = {}
        for layer, c in zip(self.layers, cache):
            local = layer.attention.local
            if c is not None or local not in masks:
                masks[local] = create_attention_mask(h, c, window_size=window if local else None)
            h = layer(h, masks[local], c)
        return self.norm(h)


class LanguageModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = self.args = config
        self.model_type = config.model_type
        self.model = Backbone(config)
        self.output = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def __call__(self, inputs=None, cache=None, inputs_embeds=None, input_embeddings=None, **kwargs):
        inputs = kwargs.get('input_ids') if inputs is None else inputs
        h = self.model(inputs, cache, input_embeddings if inputs_embeds is None else inputs_embeds)
        return LanguageModelOutput(logits=self.output(h.astype(COMPUTE)).astype(STREAM))

    def make_cache(self):
        window = self.config.local_attention_window
        return [RotatingKVCache(max_size=window, keep=0) if layer.attention.local else KVCache()
                for layer in self.model.layers]

    @property
    def layers(self):
        return self.model.layers

    @property
    def head_dim(self):
        return per_head(self.config)

    @property
    def n_kv_heads(self):
        return self.config.num_key_value_heads


# The published layout's names that are not this module tree's own (the rest are, under 'language_model.model.').
_TOP = {'tok_embeddings.weight': 'model.embed_tokens.weight', 'norm.weight': 'model.norm.weight',
        'output.weight': 'output.weight'}
_EXPERT_PARTS = {'': 'weight', '_scale': 'scales'}


def published(name, value):
    """A tensor of the published layout as this module tree names and holds it: (name, value).  The layers' own
    names are this tree's (`layers.<n>.attention.wqkv.weight`, `...post_ffn_residual.scale`, ...) but for the MoE
    block's: the routed experts' `up_proj` / `down_proj` (MXFP4 as uint8) and their `_scale`, the shared expert's
    `shared_up_proj` / `shared_down_proj` ([in, out]) and output norm, and the experts' output norms (`.scale`)."""
    if name in _TOP:
        return 'language_model.' + _TOP[name], value
    if not name.startswith('layers.'):
        return name, value
    head, sep, leaf = name.partition('.feed_forward.')
    at = f'language_model.model.{head}.feed_forward.'
    if sep:
        for proj in ('up_proj', 'down_proj'):
            for suffix, part in _EXPERT_PARTS.items():
                if leaf == proj + suffix:
                    if part == 'weight' and value.dtype == mx.uint8:
                        value = value.view(mx.uint32)          # MXFP4: eight values a word, the first low
                    return f'{at}switch_mlp.{proj}.{part}', value
        if leaf in ('shared_up_proj', 'shared_down_proj'):
            return f'{at}shared.{leaf}.weight', value.T
        if leaf == 'shared_expert_output_norm.scale':
            return f'{at}shared.output_norm.weight', value
        if leaf == 'expert_output_norm.scale':
            return f'{at}expert_output_norm', value
    return 'language_model.model.' + name, value


def sanitize(weights):
    return dict(published(k, v) for k, v in weights.items())


class Model(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.language_model = LanguageModel(config)

    def get_input_embeddings(self, input_ids=None, pixel_values=None, **kwargs):
        from mlx_vlm.models.base import InputEmbeddingsFeatures
        if pixel_values is not None:
            raise ValueError('Ergo reads text only')
        return InputEmbeddingsFeatures(inputs_embeds=self.language_model.model.embed_tokens(input_ids))

    def __call__(self, input_ids, pixel_values=None, mask=None, cache=None, **kwargs):
        if pixel_values is not None:
            raise ValueError('Ergo reads text only')
        return self.language_model(input_ids, cache=cache, **kwargs)

    def sanitize(self, weights):
        """The published layout's tensors as this tree's (`sanitize`); where they hold the routed experts as MXFP4
        blocks with E8M0 scales (uint8), this tree's experts made MXFP4 layers first, so that mlx-vlm installs them
        whatever the checkpoint's config says of its quantization."""
        named = sanitize(weights)
        if any(k.endswith('.switch_mlp.up_proj.scales') and v.dtype == mx.uint8 for k, v in named.items()):
            mxfp4_experts(self)
        return named

    @property
    def layers(self):
        return self.language_model.layers

    def make_cache(self):
        return self.language_model.make_cache()


def mxfp4_experts(model):
    """`model`'s routed experts (`switch_mlp`) made MXFP4 layers where they are not quantized yet.  Whether any was."""
    found = []

    def take(path, module):
        ok = isinstance(module, SwitchLinear) and '.switch_mlp.' in f'.{path}.'
        found.append(ok)
        return ok
    nn.quantize(model, group_size=32, bits=4, mode='mxfp4', class_predicate=take)
    return any(found)
