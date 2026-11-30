import pytest
import torch
import torch.nn as nn

from model_architecture.contrastive_loss import ContrastiveLoss
from model_architecture.timeseries_embed import embed_dim


class MockEncoder(nn.Module):
    """
    Lightweight encoder for testing ContrastiveLoss independently.

    Projects each input time series into an embedding and returns it
    as the final CLS token.
    """

    def __init__(self, sequence_length=32):
        super().__init__()
        self.projection = nn.Linear(sequence_length, embed_dim)
        self.call_count = 0

    def forward(self, x, valid_length=None, hidden=None):
        self.call_count += 1

        cls = self.projection(x).unsqueeze(1)

        return cls, None


@pytest.fixture
def sample_input():
    # Four time series, each containing 32 readings.
    x = torch.randn(4, 32)
    valid_length = torch.tensor([32, 24, 16, 8])

    # Padding is at the beginning of each series.
    for i, length in enumerate(valid_length):
        x[i, : 32 - length] = 0

    return x, valid_length


@pytest.fixture
def contrastive_loss():
    return ContrastiveLoss()


@pytest.fixture
def encoder():
    return MockEncoder(sequence_length=32)


# --------------------------------------------------
# Initialization tests
# --------------------------------------------------


def test_default_initialization():
    """The loss should use the expected default hyperparameters."""
    loss = ContrastiveLoss()

    assert loss.temperature == 0.1
    assert loss.noise_ratio == 0.02
    assert loss.scale_range == (0.9, 1.1)


def test_custom_initialization():
    """The loss should accept custom hyperparameters."""
    loss = ContrastiveLoss(
        temperature=0.2,
        noise_ratio=0.05,
        scale_range=(0.8, 1.2),
    )

    assert loss.temperature == 0.2
    assert loss.noise_ratio == 0.05
    assert loss.scale_range == (0.8, 1.2)


# --------------------------------------------------
# Augmentation tests
# --------------------------------------------------


def test_augmentation_preserves_shape(contrastive_loss, sample_input):
    """Augmentation should preserve the input dimensions."""
    x, valid_length = sample_input

    augmented = contrastive_loss.augment(x, valid_length)

    assert augmented.shape == x.shape


def test_augmentation_preserves_padding(sample_input):
    """Readings used for front padding should remain unchanged."""
    x, valid_length = sample_input

    loss = ContrastiveLoss(
        noise_ratio=0.1,
        scale_range=(0.5, 1.5),
    )

    augmented = loss.augment(x, valid_length)

    for i, length in enumerate(valid_length):
        padding_length = x.shape[1] - length.item()

        assert torch.equal(
            augmented[i, :padding_length],
            x[i, :padding_length],
        )


def test_augmentation_changes_real_readings(sample_input):
    """Real readings should be affected by augmentation."""
    x, valid_length = sample_input

    loss = ContrastiveLoss(
        noise_ratio=0.2,
        scale_range=(0.5, 1.5),
    )

    torch.manual_seed(42)
    augmented = loss.augment(x, valid_length)

    for i, length in enumerate(valid_length):
        real_start = x.shape[1] - length.item()

        assert not torch.equal(
            augmented[i, real_start:],
            x[i, real_start:],
        )


def test_augmentation_scaling_range():
    """Scaling without noise should use a factor within the configured range."""
    x = torch.ones(8, 32)
    valid_length = torch.full((8,), 32)

    loss = ContrastiveLoss(
        noise_ratio=0.0,
        scale_range=(0.8, 1.2),
    )

    augmented = loss.augment(x, valid_length)

    # Each series receives one scaling factor.
    scale_factors = augmented[:, 0]

    assert torch.all(scale_factors >= 0.8)
    assert torch.all(scale_factors <= 1.2)

    # All readings within a series should have the same scale factor.
    for i in range(8):
        assert torch.allclose(
            augmented[i],
            torch.full_like(augmented[i], scale_factors[i]),
        )


def test_augmentation_zero_noise_and_unit_scaling(sample_input):
    """With no noise and scaling fixed at 1, augmentation should do nothing."""
    x, valid_length = sample_input

    loss = ContrastiveLoss(
        noise_ratio=0.0,
        scale_range=(1.0, 1.0),
    )

    augmented = loss.augment(x, valid_length)

    torch.testing.assert_close(augmented, x)


def test_two_augmentations_are_independent(sample_input):
    """Two augmentation calls should generally produce different views."""
    x, valid_length = sample_input

    loss = ContrastiveLoss(
        noise_ratio=0.1,
        scale_range=(0.8, 1.2),
    )

    torch.manual_seed(42)
    view1 = loss.augment(x, valid_length)
    view2 = loss.augment(x, valid_length)

    assert not torch.equal(view1, view2)


# --------------------------------------------------
# Forward pass tests
# --------------------------------------------------


def test_loss_returns_scalar(contrastive_loss, encoder, sample_input):
    """The contrastive loss should return a single scalar."""
    x, valid_length = sample_input

    loss = contrastive_loss(encoder, x, valid_length)

    assert loss.dim() == 0


def test_loss_is_finite(contrastive_loss, encoder, sample_input):
    """The loss should not contain NaN or infinite values."""
    x, valid_length = sample_input

    loss = contrastive_loss(encoder, x, valid_length)

    assert torch.isfinite(loss)


def test_encoder_called_twice(contrastive_loss, encoder, sample_input):
    """The encoder should process both augmented views."""
    x, valid_length = sample_input

    contrastive_loss(encoder, x, valid_length)

    assert encoder.call_count == 2


def test_loss_supports_different_batch_sizes():
    """The loss should work with different batch sizes of at least two."""
    for batch_size in [2, 4, 8, 16]:
        x = torch.randn(batch_size, 32)
        valid_length = torch.full((batch_size,), 32)

        encoder = MockEncoder()
        loss_fn = ContrastiveLoss()

        loss = loss_fn(encoder, x, valid_length)

        assert loss.dim() == 0
        assert torch.isfinite(loss)


def test_loss_with_variable_length_series(contrastive_loss, encoder, sample_input):
    """The loss should support series with different valid lengths."""
    x, valid_length = sample_input

    loss = contrastive_loss(encoder, x, valid_length)

    assert torch.isfinite(loss)


def test_batch_size_one_raises_error(contrastive_loss, encoder):
    """InfoNCE requires at least two series to provide negative examples."""
    x = torch.randn(1, 32)
    valid_length = torch.tensor([32])

    with pytest.raises(ValueError, match="at least 2"):
        contrastive_loss(encoder, x, valid_length)


# --------------------------------------------------
# Gradient tests
# --------------------------------------------------


def test_gradients_flow_to_encoder(contrastive_loss, encoder, sample_input):
    """The contrastive loss should propagate gradients through the encoder."""
    x, valid_length = sample_input

    loss = contrastive_loss(encoder, x, valid_length)
    loss.backward()

    for parameter in encoder.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_encoder_gradients_are_nonzero(contrastive_loss, encoder, sample_input):
    """The encoder should receive a learning signal from the loss."""
    x, valid_length = sample_input

    loss = contrastive_loss(encoder, x, valid_length)
    loss.backward()

    gradients = [
        parameter.grad
        for parameter in encoder.parameters()
        if parameter.grad is not None
    ]

    assert any(torch.any(gradient != 0) for gradient in gradients)


def test_input_does_not_require_grad(contrastive_loss, encoder, sample_input):
    """The loss should work when the original input does not require gradients."""
    x, valid_length = sample_input

    assert not x.requires_grad

    loss = contrastive_loss(encoder, x, valid_length)
    loss.backward()

    assert torch.isfinite(loss)
