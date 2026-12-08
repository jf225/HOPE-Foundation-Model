import pytest
import torch
import torch.nn as nn

from model_architecture.CMS_Adaptive_Gating_1 import (
    CMS_Adaptive,
    AdaptiveCMSOptimizer,
    non_cms_parameters,
)


@pytest.fixture
def cms():
    return CMS_Adaptive(
        dim=4,
        hidden_dims=[8],
        update_rates=[2, 4, 8],
        use_norm=False,
    )


# 1. CMS forward pass and output shape
def test_cms_forward(cms):
    x = torch.randn(2, 10, 4)

    output = cms(x)

    assert output.shape == x.shape
    assert torch.isfinite(output).all()


# 2. CMS gradients
def test_cms_gradients(cms):
    x = torch.randn(2, 5, 4, requires_grad=True)

    loss = cms(x).square().mean()
    loss.backward()

    assert x.grad is not None

    for block in cms.blocks:
        for parameter in block.parameters():
            assert parameter.grad is not None


# 3. Update rates and validation
def test_set_update_rates(cms):
    cms.set_update_rates([1, 3, 6])

    assert cms.update_rates.tolist() == [1, 3, 6]

    with pytest.raises(ValueError):
        cms.set_update_rates([1, 2])


# 4. Optimizer update schedule
def test_update_schedule(cms):
    optimizer = AdaptiveCMSOptimizer(cms, lrs=0.01)

    expected = [
        [False, False, False],
        [True, False, False],
        [False, False, False],
        [True, True, False],
        [False, False, False],
        [True, False, False],
        [False, False, False],
        [True, True, True],
    ]

    for expected_fired in expected:
        assert optimizer.step() == expected_fired


# 5. Gradient accumulation and parameter updates
def test_gradient_accumulation(cms):
    optimizer = AdaptiveCMSOptimizer(
        cms,
        lrs=0.1,
        optimizer_cls=torch.optim.SGD,
        average=False,
    )

    parameter = next(cms.blocks[0].parameters())
    original = parameter.detach().clone()

    for _ in range(2):
        for p in cms.blocks[0].parameters():
            if p.grad is None:
                p.grad = torch.ones_like(p)
            else:
                p.grad.add_(torch.ones_like(p))

        optimizer.step()

    assert not torch.equal(parameter, original)

    for p in cms.blocks[0].parameters():
        assert p.grad is None


# 6. Gate proposal respects rate ordering and bounds
def test_gate_proposal(cms):
    optimizer = AdaptiveCMSOptimizer(
        cms,
        lrs=0.01,
        min_rate=1,
        max_rate=10,
    )

    changed = optimizer.propose()
    rates = cms.update_rates.tolist()

    assert changed
    assert rates == sorted(rates)
    assert all(1 <= rate <= 10 for rate in rates)


# 7. Improved trial is accepted; worse trial is rejected
def test_gate_acceptance_and_rejection(cms):
    optimizer = AdaptiveCMSOptimizer(cms, lrs=0.01)

    # Establish baseline and propose a new rate.
    optimizer.gates_step(metric=10.0)

    level, old_rate = optimizer.trial
    proposed_rate = cms.update_rates[level].item()

    # Worse metric: reject the proposal.
    optimizer.gates_step(metric=11.0)

    assert cms.update_rates[level].item() == old_rate
    assert optimizer.trial is None

    # The next proposal should be tested.
    optimizer.gates_step(metric=11.0)

    level, old_rate = optimizer.trial
    proposed_rate = cms.update_rates[level].item()

    # Better metric: accept the proposal.
    optimizer.gates_step(metric=9.0)

    assert cms.update_rates[level].item() == proposed_rate


# 8. Automatic versus manual gate updates
def test_update_paradigms(cms):
    automatic = AdaptiveCMSOptimizer(
        cms,
        lrs=0.01,
        paradigm=0,
    )

    for _ in range(8):
        automatic.step(loss=1.0)

    assert automatic.trial is not None

    manual_cms = CMS_Adaptive(
        dim=4,
        hidden_dims=[8],
        update_rates=[2, 4, 8],
        use_norm=False,
    )

    manual = AdaptiveCMSOptimizer(
        manual_cms,
        lrs=0.01,
        paradigm=1,
    )

    for _ in range(8):
        manual.step(loss=1.0)

    assert manual.trial is None

    manual.gates_step()
    assert manual.trial is not None


# 9. Non-CMS parameter filtering
def test_non_cms_parameters(cms):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.cms = cms
            self.classifier = nn.Linear(4, 2)

    model = Model()

    parameters = non_cms_parameters(model, cms)
    classifier_ids = {id(p) for p in model.classifier.parameters()}

    assert {id(p) for p in parameters} == classifier_ids


# 10. Optimizer state save and restore
def test_optimizer_state_restore(cms):
    optimizer = AdaptiveCMSOptimizer(cms, lrs=0.01)

    optimizer.step(loss=2.0)
    optimizer.gates_step(metric=10.0)

    state = optimizer.state_dict()

    new_cms = CMS_Adaptive(
        dim=4,
        hidden_dims=[8],
        update_rates=[2, 4, 8],
        use_norm=False,
    )

    new_optimizer = AdaptiveCMSOptimizer(new_cms, lrs=0.01)
    new_optimizer.load_state_dict(state)

    assert new_optimizer.step_count == optimizer.step_count
    assert new_cms.update_rates.tolist() == cms.update_rates.tolist()
    assert new_optimizer.direction == optimizer.direction
    assert new_optimizer.trial == optimizer.trial
