"""Amazon Ergo's experts of two projections (up and down, no gate) through Quanteeze's expert paths: its published
checkpoint read as stacked experts (q2_experts), its MXFP4 experts made MXFP4 layers as it loads (arch.ergo.prepare),
and served on demand from the checkpoint (demand.Demand: banks of up and down, the STM core declined) with the same
logits as the model held whole -- a prompt and cached decode steps."""
import json

import mlx.core as mx
import numpy as np
import pytest

import quanteeze  # noqa: F401 -- gives mlx-vlm the model
from quanteeze import arch, demand, fitting, q2_experts

from test_ergo_model import IDS, TINY, _arch, _published, _weights


@pytest.fixture
def checkpoint(tmp_path):
    model = _arch().Model(_arch().ModelConfig.from_dict(dict(TINY)))
    (tmp_path / 'config.json').write_text(json.dumps(TINY))
    mx.save_safetensors(str(tmp_path / 'model.safetensors'), _published(_weights(model)))
    return tmp_path


def _load(path):
    """The model as the server loads it: the published layout installed (its sanitize making the experts MXFP4
    layers), then the arch's prepare (the matrices beside the experts to QUANTEEZE_NON_EXPERT_BITS)."""
    a = _arch()
    model = a.Model(a.ModelConfig.from_dict(dict(TINY)))
    model.load_weights(list(model.sanitize(mx.load(str(path / 'model.safetensors'))).items()), strict=True)
    arch.get('ergo').prepare(model, path)
    mx.eval(model.parameters())
    return model


def test_the_published_experts_are_read_as_stacked_ones(checkpoint):
    ck = q2_experts.Checkpoint(checkpoint)
    assert ck.template == 'layers.{layer}.feed_forward.switch_mlp.{projection}.{name}'
    assert ck.projections(1) == ('up_proj', 'down_proj') and ck.projections(0) == ()      # layer 0: dense
    assert ck.mode(1, 'up_proj') == 'mxfp4'
    assert ck.quantization(1, 'up_proj', TINY['hidden_size']) == (32, 4)
    assert not any(n.endswith(('feed_forward.up_proj', 'feed_forward.up_proj_scale')) for n in ck.tensors)
    buffers = ck.buffers(1, 'up_proj')
    got = ck.expert(1, 'up_proj', 3, buffers)
    blocks = mx.load(str(checkpoint / 'model.safetensors'))
    assert got[0].dtype == mx.uint32 and mx.array_equal(got[0][0].view(mx.uint8), blocks['layers.1.feed_forward.up_proj'][3])
    assert mx.array_equal(got[1][0], blocks['layers.1.feed_forward.up_proj_scale'][3])


def test_the_experts_are_found_with_their_two_projections(checkpoint):
    model = _load(checkpoint)
    switch = arch.switch_of(model.layers[1])
    assert switch is not None and arch.switch_of(model.layers[0]) is None
    assert arch.projections(switch) == ('up_proj', 'down_proj')
    assert switch.up_proj.mode == 'mxfp4' and switch.down_proj.mode == 'mxfp4'
    per_expert = 2 * TINY['hidden_size'] * TINY['moe_intermediate_size']
    assert fitting.weights(switch) == TINY['num_experts'] * per_expert and fitting.switch_bits(switch) == 4


def test_served_on_demand_the_logits_are_the_model_s_held_whole(checkpoint):
    held, served = _load(checkpoint), _load(checkpoint)
    arch.get('ergo').install(held)
    dem = demand.Demand(served, q2_experts.Checkpoint(checkpoint), budget_bytes=1, workers=2)
    try:
        assert dem.projections == ('up_proj', 'down_proj') and dem.slots < TINY['num_experts']
        assert getattr(dem, '_stm', None) is None and 'gate, up and down' in (dem._stm_why or '')
        assert mx.array_equal(held(IDS).logits, served(IDS).logits)
        c1, c2 = held.make_cache(), served.make_cache()
        a = [held(IDS[:, :10], cache=c1).logits]
        b = [served(IDS[:, :10], cache=c2).logits]
        for i in range(10, IDS.shape[1]):
            a.append(held(IDS[:, i:i + 1], cache=c1).logits)
            b.append(served(IDS[:, i:i + 1], cache=c2).logits)
        assert mx.array_equal(mx.concatenate(a, axis=1), mx.concatenate(b, axis=1))
        assert dem.misses > 0                                  # experts read from the checkpoint as they were asked
        bank = dem.switches[1]
        assert bank.projections == ('up_proj', 'down_proj') and bank.gate_proj is None
        assert np.all(bank.route[bank.experts] == np.arange(bank.experts.size))
    finally:
        dem.close()
