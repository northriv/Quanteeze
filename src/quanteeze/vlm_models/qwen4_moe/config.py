# SPDX-License-Identifier: GPL-2.0-only OR LicenseRef-PolyForm-Shield-1.0.0
"""Qwen4 MoE's configuration (Qwen4-35B-A3B, 2026-12-04), as mlx-vlm's Qwen4-Exp (Qwen3.8 Flash-Next) reads it.

transformers' Qwen4Moe classes are its Qwen4Exp classes renamed: Qwen4MoeTextConfig(Qwen4ExpTextConfig) changes no
field the checkpoints leave out (seed 1234, norm_topk_prob, the n-gram hash), only the defaults of the QSA indexer,
which Qwen4's config.json gives whole.  So the model is mlx-vlm's Qwen4-Exp under another name: these classes take
`qwen4_moe`, `qwen4_moe_text` and `qwen4_moe_vision` where mlx-vlm's take its own, and the rest is theirs.

- layer_types: transformers saves a QSA layer as `indexed_attention` (Qwen4MoeTextConfig's mtp_layer_types; mlx-lm
  reads the main layers' so too), mlx-vlm knows it as `full_attention`.
- the vision tower: mlx-vlm's Qwen3-VL tower takes the model types it knows by name, Flash-Next's among them; Qwen4's
  is Flash-Next's (27 blocks, no deepstack), so its type is read as Flash-Next's.
- a text-only build's `vision_config` of null is read as the default tower, which mlx-vlm then drops for want of
  weights (utils._drop_modules_without_weights): Qwen3.5's Model builds a tower from whatever it is given.
"""
from dataclasses import dataclass

from mlx_vlm.models.qwen3_vl.config import _config_kwargs, _maybe_deserialize_config
from mlx_vlm.models.qwen4_exp import config as _exp

MODEL_TYPE = 'qwen4_moe'
VISION_TYPES = ('qwen4_moe', 'qwen4_moe_vision')
QSA_NAMES = ('indexed_attention',)       # transformers' name of a QSA layer; mlx-vlm's is full_attention


@dataclass
class VisionConfig(_exp.VisionConfig):
    model_type: str = 'qwen4_moe_vision'

    def __post_init__(self):
        if self.model_type in VISION_TYPES:
            self.model_type = 'qwen4_exp_vision'
        super().__post_init__()


@dataclass
class TextConfig(_exp.TextConfig):
    def __post_init__(self):
        if self.layer_types is not None:
            self.layer_types = ['full_attention' if kind in QSA_NAMES else kind for kind in self.layer_types]
        super().__post_init__()


@dataclass
class ModelConfig(_exp.ModelConfig):
    @classmethod
    def from_dict(cls, params):
        params = dict(params)
        params['vision_config'] = _maybe_deserialize_config(VisionConfig, params.get('vision_config') or {})
        params['text_config'] = _maybe_deserialize_config(TextConfig, params.get('text_config'),
                                                          require_all_fields=True)
        return cls(**_config_kwargs(cls, params))
