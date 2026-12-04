# SPDX-License-Identifier: GPL-2.0-only OR LicenseRef-PolyForm-Shield-1.0.0
"""Qwen4 MoE (Qwen4-35B-A3B) as mlx-vlm's Qwen4-Exp, from any of the checkpoints made of it.

Qwen's own (bf16, `model.language_model.` and `model.visual.`) and those mlx-vlm writes (`language_model.`,
`vision_tower.`, the n-gram table in `shards.<n>`) are Flash-Next's layout: Qwen4-Exp's sanitize takes them.

mlx-lm's (ml-explore/mlx-lm#2141, which made mlx-community's Qwen4-35B-A3B-{3,4,6}bit and their -text builds) are
another layout, its port's own (mlx_lm/models/qwen4_exp/checkpoint.py).  from_mlx_lm() undoes it:

- names: `model.` for the language model (here `language_model.model.`), `lm_head.` (`language_model.lm_head.`),
  `model.vision_tower.` (`vision_tower.`);
- each layer's hyper-connections: the block inject's rows were put after the mix down's (one matmul for both); they
  are taken off again into block_inject_weight -- rows of a quantized matrix, its scales and biases with them,
  exactly;
- the n-gram table: one table a head (`ngram_embedding.<h>`), where mlx-vlm keeps the heads' tables end to end in
  equal row shards.  The heads' tables are taken as the shards as they are (HeadTables: no row copied), and the rows
  mlx-vlm pads the table to (make_ngram_vocab_size_divisible_by), which no hash reaches, are a shard of zeros;
- the n-gram hash constants, which mlx-lm checks against the config and drops, are the model's own (built from the
  same config);
- the patch embedding: a Linear of the torch Conv3d's weight flattened; it is made the Conv3d's weight, as mlx-vlm
  holds it, again;
- the norms that scale by (1 + w): mlx-lm folded the 1 into them.  quanteeze.checkpoints takes it off as the
  weights are loaded, as it does for TensorFold's Flash-Next (the norms found by what they do).
"""
import re
import sys

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.qwen4_exp.language import ShardedEmbedding
from mlx_vlm.models.qwen4_exp.qwen4_exp import Model as _Qwen4Exp

from .config import ModelConfig  # noqa: F401 -- mlx-vlm finds the model's config beside it

PARTS = ('weight', 'scales', 'biases')
_PART = r'\.(?P<part>weight|scales|biases)$'
HEAD_TABLE = re.compile(r'^(?P<table>.+\.ple\.ple_embedding\.ngram_embedding)\.(?P<h>\d+)' + _PART)
MERGED = re.compile(r'^(?P<p>.+\.layers\.\d+\.(attn|mlp)_hyper_connection)\.input_mix_weight_down' + _PART)


def mlx_lm_layout(weights):
    """Whether the checkpoint's weights are named as mlx-lm's port names them (`model.layers.`, `model.embed_tokens.`),
    not as Qwen's (`model.language_model.`) or mlx-vlm's (`language_model.`)."""
    return any(k.startswith(('model.layers.', 'model.embed_tokens.')) for k in weights) and not any(
        k.startswith(('model.language_model.', 'language_model.')) for k in weights)


class HeadTables(ShardedEmbedding):
    """mlx-vlm's sharded n-gram embedding over shards of the sizes given (one a head's table, then the padding),
    where its own divides the table into equal shards: the same rows at the same places, looked up by its code."""

    def __init__(self, sizes, dims):
        nn.Module.__init__(self)
        self.shard_sizes = tuple(int(s) for s in sizes)
        self.shards = [nn.Embedding(size, dims) for size in self.shard_sizes]
        offsets = [0]
        for size in self.shard_sizes:
            offsets.append(offsets[-1] + size)
        self.shard_offsets = tuple(offsets)
        self.dims = dims


def _rename(key):
    if key.startswith('model.vision_tower.'):
        return 'vision_tower.' + key[len('model.vision_tower.'):]
    if key.startswith('model.'):
        return 'language_model.' + key
    if key.startswith('lm_head.'):
        return 'language_model.' + key
    return key


def _patch_embed(model, key, value, weights):
    """The patch embedding's Linear weight (out, C*T*P*P, torch's order) as mlx-vlm's Conv3d weight
    (out, T, P, P, C).  `key` is the checkpoint's own name, as `weights` holds it."""
    if value.ndim != 2:
        return value
    if f'{key[:-len("weight")]}scales' in weights:
        raise ValueError(f'{key}: a quantized patch embedding cannot be made a Conv3d again')
    vision = model.config.vision_config
    t, p, c = vision.temporal_patch_size, vision.patch_size, vision.in_channels
    return value.reshape(value.shape[0], c, t, p, p).transpose(0, 2, 3, 4, 1)


def from_mlx_lm(model, weights):
    """The weights of an mlx-lm checkpoint of Qwen4 MoE named and laid out as Qwen4-Exp's sanitize takes them, the
    model's n-gram tables made HeadTables where the checkpoint holds them (see the module's docstring)."""
    text = model.config.text_config
    lowrank, hc = text.hc_lowrank, text.hc_count
    out = {}
    for key, value in weights.items():
        if key.startswith(('mtp.', 'model.mtp.')):
            out[key] = value                             # (Qwen4-Exp's sanitize, or quanteeze.checkpoints, drops it)
            continue
        raw, key = key, _rename(key)
        if key.startswith('vision_tower.') and key.endswith('patch_embed.proj.weight'):
            value = _patch_embed(model, raw, value, weights)
        out[key] = value
    for key in [k for k in out if MERGED.match(k)]:
        m = MERGED.match(key)
        inject = f'{m["p"]}.block_inject_weight.{m["part"]}'
        if inject in out or out[key].shape[-2] != lowrank + hc:
            continue
        merged = out.pop(key)
        out[key], out[inject] = merged[..., :lowrank, :], merged[..., lowrank:, :]
    tables = {}
    for key in [k for k in out if HEAD_TABLE.match(k)]:
        m = HEAD_TABLE.match(key)
        tables.setdefault(m['table'], {}).setdefault(int(m['h']), {})[m['part']] = out.pop(key)
    layers = model.language_model.model.layers
    for i, layer in enumerate(layers):
        ple = getattr(layer, 'ple', None)
        if ple is None:
            continue
        embedding = ple.ple_embedding
        base = f'language_model.model.layers.{i}.ple.ple_embedding'
        for name in ('layer_multipliers', 'ngram_heads_vocab_sizes', 'ngram_heads_offsets'):
            out.setdefault(f'{base}.{name}', getattr(embedding, name))
        heads = tables.pop(f'{base}.ngram_embedding', None)
        own = embedding.ngram_embedding
        if heads is None or not isinstance(own, ShardedEmbedding):
            # read from the SSD (a quanteeze.ple_store view): what heads the view's shards still hold are left over
            # (a shard of tables alone is left out of it, as mlx-community's Qwen4-35B-A3B-4bit has), not the model's
            continue
        if sorted(heads) != list(range(embedding.ngram_heads)):
            raise ValueError(f'{base}: the checkpoint holds the n-gram tables of heads {sorted(heads)}, '
                             f'not of its {embedding.ngram_heads}')
        sizes = [int(heads[h]['weight'].shape[0]) for h in range(embedding.ngram_heads)]
        want = [int(s) for s in embedding.ngram_heads_vocab_sizes.tolist()]
        if sizes != want:
            raise ValueError(f'{base}: head tables of {sizes} rows, the config\'s hash takes {want}')
        padded, dims = own.shard_offsets[-1], own.dims
        pad = padded - sum(sizes)
        dtype = heads[0].get('scales', heads[0]['weight']).dtype
        if not mx.issubdtype(dtype, mx.floating):
            dtype = mx.bfloat16
        embedding.ngram_embedding = HeadTables(sizes + ([pad] if pad else []), dims)
        for h in range(embedding.ngram_heads):
            for part, array in heads[h].items():
                out[f'{base}.ngram_embedding.shards.{h}.{part}'] = array
        if pad:
            out[f'{base}.ngram_embedding.shards.{embedding.ngram_heads}.weight'] = mx.zeros((pad, dims), dtype)
    if tables:
        raise ValueError(f'n-gram tables of no PLE layer: {sorted(tables)}')
    return out


class Model(_Qwen4Exp):
    def sanitize(self, weights):
        if mlx_lm_layout(weights):
            print('quanteeze: an mlx-lm checkpoint of Qwen4 MoE: read in mlx-vlm\'s layout '
                  '(quanteeze.vlm_models.qwen4_moe)', file=sys.stderr, flush=True)
            weights = from_mlx_lm(self, weights)
        return super().sanitize(weights)
