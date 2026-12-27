"""Enabling a vocabulary under torch.inference_mode() must allow later updates."""

from contextlib import nullcontext

import pytest
import torch
from conftest import TINY_VOCABULARY, clips, fast_on_cpu

from haas_asr import boosting
from haas_asr.fast import _nemo_patches
from haas_asr.modes import decoding_computer


@pytest.mark.parametrize("decode_fails", [False, True])
def test_vocabulary_removal_after_parameter_conversion(model, decode_fails):
    # Cleanup must also preserve any error raised by the decoder.
    outcome = pytest.raises(RuntimeError, match="decoder failed") if decode_fails else nullcontext()
    with torch.inference_mode():
        boosting.enable(model)
        assert torch.is_inference_mode_enabled()
        multi = decoding_computer(model.decoding).biasing_multi_model
        requests = boosting.requests(TINY_VOCABULARY, 1, model.tokenizer)
        with outcome, boosting.registered(model, requests):
            assert multi.model2active.any()
            # NeMo disables inference mode for device moves. Force a copy on CPU via dtype.
            with torch.inference_mode(False):
                multi.to(dtype=torch.float64)
            if decode_fails:
                raise RuntimeError("decoder failed")
    assert requests[0].biasing_cfg.multi_model_id is None
    assert multi.num_states_total == multi.num_arcs_extended_total == 0
    assert not multi.model2active.any()


def test_fast_reuses_vocabulary_outside_inference_mode(model, restore_nemo, monkeypatch):
    # Keep cached inference tensors from leaking into other tests.
    monkeypatch.setattr(_nemo_patches._B2H_CACHE, "bufs", {}, raising=False)
    fast = fast_on_cpu(model)
    audio = clips()
    with torch.inference_mode():
        expected = fast(audio, vocabulary=TINY_VOCABULARY)
    with torch.no_grad():
        assert fast(audio, vocabulary=TINY_VOCABULARY) == expected
