# SPDX-License-Identifier: GPL-2.0-only OR LicenseRef-PolyForm-Shield-1.0.0
"""Amazon Ergo (model_type `ergo`: quanteeze.vlm_models.ergo, which mlx-vlm loads as its own).

Its routed experts are up and down alone, no gate (`quanteeze.arch.projections`): the on-demand banks
(`quanteeze.demand`) hold those two, their decode goes through MLX's ops (`expert_qmv.decode`: the fused kernels
compute a gate with the up), and the STM core, which registers gate, up and down, is not used for it.

prepare(model, path), as the model loads: the routed experts made MXFP4 layers where the checkpoint stores them so
(its uint8 blocks and E8M0 scales, `q2_experts.PUBLISHED_RE`), which mlx-vlm would otherwise build as bf16 -- four
times their bytes."""
import mlx.nn as nn


def install(model):
    """Nothing beyond the switches' own hooks (`Arch.install`)."""
    return {}


def _moe_layers(model):
    from . import decoder_layers, switch_of
    return [i for i, layer in enumerate(decoder_layers(model)) if switch_of(layer) is not None]


def prepare(model, path):
    """The routed experts quantized to MXFP4 layers where the checkpoint at `path` stores them in MXFP4 and they are
    not quantized yet.  Whether it changed anything."""
    from mlx_vlm.models.switch_layers import SwitchLinear
    from .. import q2_experts
    from . import decoder_layers, switch_of
    layers = _moe_layers(model)
    if not layers:
        return False
    switch = switch_of(decoder_layers(model)[layers[0]])
    if not isinstance(switch.up_proj, SwitchLinear):
        return False
    try:
        mode = q2_experts.Checkpoint(path).mode(layers[0], 'up_proj')
    except Exception:                                   # noqa: BLE001 -- not a checkpoint of known experts
        mode = None
    if mode != 'mxfp4':
        return False
    nn.quantize(model, group_size=32, bits=4, mode='mxfp4',
                class_predicate=lambda p, m: hasattr(m, 'to_quantized') and 'switch_mlp' in p)
    return True
