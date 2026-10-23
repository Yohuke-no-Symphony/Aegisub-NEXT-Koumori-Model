import pytest
import torch

from koumori.ml.contextual_model import ContextualExportModel, ContextualTimingModel
from koumori.ml.model import TimingModel


def test_zero_residual_reproduces_parent_for_arbitrary_semantic_context():
    torch.manual_seed(1729)
    parent = TimingModel(3, width=4).eval()
    model = ContextualTimingModel(3, width=4, context_width=4).eval()
    model.initialize_local(parent.state_dict())
    features = torch.randn((2, 82, 2048))
    context = torch.randn((2, 768, 512))
    with torch.inference_mode():
        assert torch.equal(model(features, context), parent(features))
        assert torch.equal(model(features, -context), parent(features))
        assert ContextualExportModel(model)(features, context).shape == (2, 1024, 3, 3)


def test_frozen_local_has_no_dropout_or_gradient_during_context_training():
    model = ContextualTimingModel(2, width=4, context_width=4).train()
    assert model.training
    assert not model.local.training
    assert all(not parameter.requires_grad for parameter in model.local.parameters())
    features = torch.randn((1, 82, 2048))
    context = torch.randn((1, 768, 512))
    result = model(features, context)
    result.square().mean().backward()
    assert all(parameter.grad is None for parameter in model.local.parameters())
    assert model.correction.weight.grad.abs().sum() > 0


def test_context_correction_learns_after_the_zero_initialization_step():
    torch.manual_seed(29)
    model = ContextualTimingModel(1, width=4, context_width=4).train()
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=1e-3)
    features = torch.randn((1, 82, 2048))
    context = torch.randn((1, 768, 512))
    before = {key: value.clone() for key, value in model.local.state_dict().items()}
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        model(features, context).square().mean().backward()
        optimizer.step()
    assert model.context_projection.weight.grad.abs().sum() > 0
    assert all(torch.equal(value, before[key]) for key, value in model.local.state_dict().items())
    model.eval()
    with torch.inference_mode():
        assert not torch.equal(model(features, context), model(features, -context))


def test_local_training_is_an_explicit_reversible_policy():
    model = ContextualTimingModel(1, width=4, context_width=4)
    model.set_local_trainable(True)
    model.train()
    assert model.local.training
    assert all(parameter.requires_grad for parameter in model.local.parameters())
    model.set_local_trainable(False)
    assert not model.local.training
    assert all(not parameter.requires_grad for parameter in model.local.parameters())


@pytest.mark.parametrize("slots,width,context_width", [(0, 4, 4), (1, 0, 4), (1, 4, 0)])
def test_invalid_model_dimensions_are_rejected(slots, width, context_width):
    with pytest.raises(ValueError):
        ContextualTimingModel(slots, width, context_width)
