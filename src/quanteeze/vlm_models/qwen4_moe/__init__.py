# SPDX-License-Identifier: GPL-2.0-only OR LicenseRef-PolyForm-Shield-1.0.0
"""Qwen4 MoE (Qwen4-35B-A3B) for mlx-vlm, which has no package for it: its Qwen4-Exp under Qwen4's model type."""
from mlx_vlm.models.base import install_auto_processor_patch
from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
from mlx_vlm.models.qwen4_exp import LanguageModel, VisionModel

from .config import ModelConfig, TextConfig, VisionConfig
from .qwen4_moe import Model

install_auto_processor_patch('qwen4_moe', Qwen3VLProcessor)      # as mlx-vlm's Qwen4-Exp does for its own type

__all__ = ['LanguageModel', 'Model', 'ModelConfig', 'TextConfig', 'VisionConfig', 'VisionModel']
