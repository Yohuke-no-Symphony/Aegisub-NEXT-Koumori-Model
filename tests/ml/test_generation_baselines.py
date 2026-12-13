import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from koumori.ml.frontend import make_frontend

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/compare_generation_baselines.py"
SPEC = importlib.util.spec_from_file_location("compare_generation_baselines", SCRIPT)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


@pytest.mark.parametrize("split", ["train", "test"])
def test_baseline_rejects_nonvalidation_before_loading_cache(split):
    with pytest.raises(ValueError, match="validation"):
        module._predict(None, {"split": split})


def test_acoustic_model_applies_own_normalization_and_predicts_final_partial_core(tmp_path):
    frontend = make_frontend()
    frontend.update(normalizationMean=[1.] * 82, normalizationStd=[2.] * 82)
    source = np.full((1025, 82), 1.5, dtype=np.float32)
    source[-1] = 2.
    path = tmp_path / "source.npy"
    np.save(path, source)

    def run(names, feed):
        assert names == ["probabilities"] and set(feed) == {"features"}
        core = feed["features"][:, :3, 512:1536].transpose(0, 2, 1)
        return [core[:, :, None, :]]

    model = SimpleNamespace(encoder_key=None, head=SimpleNamespace(run=run), slots=1, frontend=frontend)
    result = module._predict(model, {"split": "validation", "features_path": str(path)})
    assert result.shape == (1025, 1, 3)
    np.testing.assert_array_equal(result[:-1], 0.25)
    np.testing.assert_array_equal(result[-1], 0.5)


def test_baseline_macro_weights_recordings_equally_and_scopes_domains():
    rows = [{"recording_id": name, "metrics": {"reference_count": n, "predicted_count": n,
             "matches_50ms": n * f1, "f1_50ms": f1, "mean_iou": iou}} for name, n, f1, iou in
            [("a", 100, 1., 1.), ("b", 1, 0., .5), ("exposed", 200, 1., 1.)]]
    report = {"recordings": rows, "domain_recordings": [{**r, "domain": "singing"} for r in rows[1:]]}
    view = module._view(report, ["a", "b"])
    assert (view["macro_f1_50ms"], view["mean_iou"]) == (0.5, 0.75)
    assert view["domains"]["singing"]["macro_f1_50ms"] == 0.
    with pytest.raises(ValueError, match="covered"):
        module._view(report, ["missing"])
