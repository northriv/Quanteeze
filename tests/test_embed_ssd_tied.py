"""quanteeze.embed_ssd: a tied token embedding stays in memory whether the language model names the tie in its `args`
(mlx-lm, most of mlx-vlm) or its `config` (mlx-vlm's Gemma 4, whose logits go through `embed_tokens.as_linear`)."""
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from quanteeze import embed_ssd

GEMMA4 = dict(hidden_size=64, num_hidden_layers=6, intermediate_size=48, num_attention_heads=4, head_dim=16,
              global_head_dim=32, num_key_value_heads=2, num_global_key_value_heads=1, attention_k_eq_v=True,
              num_kv_shared_layers=0, hidden_size_per_layer_input=0, vocab_size=128, vocab_size_per_layer_input=128,
              sliding_window=8, sliding_window_pattern=3, enable_moe_block=True, num_experts=16, top_k_experts=4,
              moe_intermediate_size=32)


def _save(path, table):
    tensors = {f'language_model.model.embed_tokens.{k}': v for k, v in tree_flatten(table.parameters())}
    mx.save_safetensors(str(path / 'model.safetensors'), tensors)


def _lm(**ties):
    """A language model holding a quantized token embedding, its tie named where `ties` says (args=, config=)."""
    lm = nn.Module()
    for where, value in ties.items():
        setattr(lm, where, type(where.title(), (), {'tie_word_embeddings': value})())
    inner = nn.Module()
    inner.embed_tokens = nn.Embedding(64, 32).to_quantized(group_size=32, bits=4)
    lm.model = inner
    model = nn.Module()
    model.language_model = lm
    mx.eval(model.parameters())
    return model


def test_tied_reads_args_and_config():
    assert embed_ssd.tied(_lm(args=True).language_model)
    assert embed_ssd.tied(_lm(config=True).language_model)
    assert embed_ssd.tied(_lm(args=False, config=True).language_model)
    assert not embed_ssd.tied(_lm(args=False).language_model)
    assert not embed_ssd.tied(_lm(config=False).language_model)
    assert not embed_ssd.tied(_lm().language_model)


def test_an_embedding_tied_in_the_config_stays_in_memory(tmp_path, monkeypatch):
    monkeypatch.setenv('QUANTEEZE_EMBED_SSD', 'on')
    model = _lm(config=True)
    table = model.language_model.model.embed_tokens
    _save(tmp_path, table)
    assert embed_ssd.install(model, tmp_path) == 0 and model.language_model.model.embed_tokens is table
    untied = _lm(config=False)                            # the same table untied: read from the SSD, as before
    _save(tmp_path, untied.language_model.model.embed_tokens)
    assert embed_ssd.install(untied, tmp_path) > 0
    assert isinstance(untied.language_model.model.embed_tokens, embed_ssd.SSDTable)


def test_gemma4_keeps_its_table_and_gives_its_logits(tmp_path, monkeypatch):
    """mlx-vlm's Gemma 4 names the tie in its config and has no args; its logits read the whole table
    (embed_tokens.as_linear), so the table stays in memory and the logits come out."""
    from mlx_vlm.models.gemma4.config import ModelConfig, TextConfig
    from mlx_vlm.models.gemma4.gemma4 import Model
    monkeypatch.setenv('QUANTEEZE_EMBED_SSD', 'on')
    model = Model(ModelConfig(text_config=TextConfig(**GEMMA4), vocab_size=GEMMA4['vocab_size'],
                              hidden_size=GEMMA4['hidden_size']))
    table = model.language_model.model.embed_tokens
    assert model.language_model.config.tie_word_embeddings and not hasattr(model.language_model, 'args')
    _save(tmp_path, table)
    assert embed_ssd.install(model, tmp_path) == 0 and model.language_model.model.embed_tokens is table
    hidden = mx.zeros((1, 1, GEMMA4['hidden_size']))
    assert model.language_model.logits_from_hidden(hidden).shape[-1] == GEMMA4['vocab_size']
