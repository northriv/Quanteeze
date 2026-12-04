# SPDX-License-Identifier: GPL-2.0-only OR LicenseRef-PolyForm-Shield-1.0.0
"""Amazon Ergo (model_type `ergo`: quanteeze.vlm_models.ergo, which mlx-vlm loads as its own).

Its routed experts are up and down alone, no gate (`quanteeze.arch.projections`): the on-demand banks
(`quanteeze.demand`) hold those two, their decode goes through MLX's ops (`expert_qmv.decode`: the fused kernels
compute a gate with the up), and the STM core, which registers gate, up and down, is not used for it.

prepare(model, path), as the model loads (lazily: nothing is read until it is evaluated):

- the routed experts made MXFP4 layers where the checkpoint stores them so (its uint8 blocks and E8M0 scales,
  `q2_experts.PUBLISHED_RE`) and they are not yet (the model's sanitize does so as mlx-vlm installs the published
  layout);
- the matrices beside the routed experts -- attention, the dense layer's MLP, the shared experts, the output head and
  the token embedding, about 51 GB in BF16 and float32 -- quantized to `QUANTEEZE_NON_EXPERT_BITS` (8 by default:
  about 24.7 GB), affine in groups of 64.  The token embedding is left as it is where it is read from the SSD
  (`QUANTEEZE_EMBED_SSD`: its rows checked against the checkpoint's values); the router, norms and gates are not
  matrices of this kind and stay as they are."""
import sys

import mlx.nn as nn

from .. import variables

GROUP = 64          # QUANTEEZE_NON_EXPERT_BITS' group size: MLX's affine default


def install(model):
    """Nothing beyond the switches' own hooks (`Arch.install`)."""
    return {}


def non_expert_bits():
    """`QUANTEEZE_NON_EXPERT_BITS`: the bits the matrices beside the routed experts are quantized to, or None (off)."""
    raw = (variables.get('QUANTEEZE_NON_EXPERT_BITS', variables.at_load()) or 'auto').strip().lower()
    if raw in ('off', '0', 'none'):
        return None
    if raw == 'auto':
        return 8
    if raw not in ('4', '8'):
        raise ValueError(f'QUANTEEZE_NON_EXPERT_BITS: auto, 8, 4, or off, not {raw}')
    return int(raw)


def quantize_non_experts(model, bits, embedding=True):
    """`model`'s linear layers outside the routed experts, and its token embedding where `embedding`, quantized to
    `bits` (affine, groups of GROUP) where they are not quantized yet.  The bytes of those quantized, as they were."""
    taken = [0]

    def take(path, module):
        if '.switch_mlp.' in f'.{path}.' or type(module) not in (nn.Linear, nn.Embedding):
            return False
        if type(module) is nn.Embedding and not embedding:
            return False
        if module.weight.shape[-1] % GROUP:
            return False
        taken[0] += module.weight.nbytes + (module.bias.nbytes if 'bias' in module else 0)
        return True
    nn.quantize(model, group_size=GROUP, bits=bits, class_predicate=take)
    return taken[0]


def _moe_layers(model):
    from . import decoder_layers, switch_of
    return [i for i, layer in enumerate(decoder_layers(model)) if switch_of(layer) is not None]


def prepare(model, path):
    """The routed experts MXFP4 layers where the checkpoint stores them so, and the matrices beside them quantized
    to `QUANTEEZE_NON_EXPERT_BITS`.  Whether it changed anything."""
    from mlx_vlm.models.switch_layers import SwitchLinear
    from .. import embed_ssd, q2_experts
    from ..vlm_models.ergo import mxfp4_experts
    from . import decoder_layers, switch_of
    done = False
    layers = _moe_layers(model)
    if layers and isinstance(switch_of(decoder_layers(model)[layers[0]]).up_proj, SwitchLinear):
        try:
            mode = q2_experts.Checkpoint(path).mode(layers[0], 'up_proj')
        except Exception:                               # noqa: BLE001 -- not a checkpoint of known experts
            mode = None
        if mode == 'mxfp4':
            done = mxfp4_experts(model)
    bits = non_expert_bits()
    if bits is not None:
        keep_embedding = embed_ssd.enabled()
        before = quantize_non_experts(model, bits, embedding=not keep_embedding)
        if before:
            print(f'quanteeze: Ergo\'s attention, dense and shared MLPs and output head'
                  f'{"" if keep_embedding else " and token embedding"} quantized to {bits} bits '
                  f'(QUANTEEZE_NON_EXPERT_BITS; {before / 1e9:.2f} GB as loaded)', file=sys.stderr, flush=True)
            done = True
    return done
