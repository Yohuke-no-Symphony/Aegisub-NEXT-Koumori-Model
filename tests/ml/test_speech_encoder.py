"""Safe source identities and encoder-only portable FP32 export."""

import numpy as np
import pytest
import torch

from koumori.ml.speech_encoder import (
    create_encoder_session,
    download_checkpoint,
    export_fp32_encoder,
    verify_checkpoint,
)


def test_untrusted_checkpoint_and_missing_offline_download_fail(tmp_path):
    with pytest.raises(FileNotFoundError, match="offline"):
        download_checkpoint(tmp_path, allow_download=False)
    checkpoint = tmp_path / "small.pt"
    checkpoint.write_bytes(b"not the official weights")
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_checkpoint(checkpoint)
    with pytest.raises(ValueError, match="digest mismatch"):
        download_checkpoint(tmp_path)


def test_encoder_export_has_only_audio_inputs_and_matches_cpu_onnx(tmp_path):
    pytest.importorskip("whisper")
    encoder = torch.nn.Sequential(torch.nn.Conv1d(80, 768, 1, stride=2), _Transpose())
    encoder.eval()
    destination = tmp_path / "encoder.onnx"
    export_fp32_encoder(encoder, destination)
    session = create_encoder_session(destination, threads=1)
    inputs = np.random.default_rng(17).normal(0, 0.1, (1, 80, 3000)).astype(np.float32)
    with torch.inference_mode():
        expected = encoder(torch.from_numpy(inputs)).numpy()
    actual = session.run(["hidden"], {"mel": inputs})[0]
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)


class _Transpose(torch.nn.Module):
    def forward(self, inputs):
        return inputs.transpose(1, 2)
