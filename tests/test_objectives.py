import numpy as np
import pandas as pd
import pytest
import torch

from multimodal_lab.cca import RidgeCCA, inverse_sqrt, paired_correlations
from multimodal_lab.data import align_modalities
from multimodal_lab.dcca import dcca_loss


def test_whitening_removes_off_diagonal_covariance():
    covariance = np.array([[4.0, 1.2], [1.2, 1.0]])
    a = inverse_sqrt(covariance)
    np.testing.assert_allclose(a.T @ covariance @ a, np.eye(2), atol=1e-12)


def test_cca_recovers_exact_shared_linear_direction():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(200, 3))
    y = (x @ np.array([1.0, 2.0, -1.0]))[:, None]
    model = RidgeCCA(n_components=1, ridge=0, standardize=False).fit(x, y)
    u, v = model.transform(x, y)
    np.testing.assert_allclose(paired_correlations(u, v), [1], atol=1e-12)
    np.testing.assert_allclose(u.var(0, ddof=1), [1], atol=1e-12)


def test_transform_reuses_training_center_and_scale():
    rng = np.random.default_rng(4)
    x, y = rng.normal(size=(30, 3)), rng.normal(size=(30, 2))
    model = RidgeCCA(n_components=1).fit(x, y)
    before = model.x_mean_.copy()
    heldout = x[:4] + 100
    actual, _ = model.transform(x=heldout)
    expected = ((heldout - model.x_mean_) / model.x_scale_) @ model.x_weights_
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_array_equal(before, model.x_mean_)


def test_torch_cholesky_objective_matches_symmetric_numpy_objective():
    rng = np.random.default_rng(5)
    h, r = rng.normal(size=(30, 3)), rng.normal(size=(30, 2))
    model = RidgeCCA(n_components=2, ridge=0.03, standardize=False).fit(h, r)
    actual = dcca_loss(torch.tensor(h), torch.tensor(r), ridge=0.03).item()
    np.testing.assert_allclose(actual, -model.regularized_correlations_.sum(), atol=1e-10)


def test_dcca_gradients_match_finite_differences():
    torch.manual_seed(7)
    h = torch.randn(8, 2, dtype=torch.float64, requires_grad=True)
    r = torch.randn(8, 3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, b: dcca_loss(a, b, ridge=0.1), (h, r), atol=1e-4)


def test_constant_representations_do_not_earn_correlation():
    loss = dcca_loss(torch.ones(10, 3), torch.ones(10, 3))
    assert loss.item() == 0


def test_repeated_outputs_only_have_one_shared_direction():
    z = torch.linspace(-1, 1, 50, dtype=torch.float64)[:, None]
    repeated = z.repeat(1, 4)
    strength = -dcca_loss(repeated, repeated, ridge=0.01).item()
    assert 0.95 < strength < 1.01


def test_id_alignment_preserves_identity_and_rejects_duplicates():
    x = pd.DataFrame({"a": [1, 2, 3]}, index=["s3", "s1", "s2"])
    y = pd.DataFrame({"b": [20, 30, 10]}, index=["s2", "s3", "s1"])
    xa, ya, dropped = align_modalities(x, y)
    assert xa.index.tolist() == ya.index.tolist() == ["s3", "s1", "s2"]
    assert ya.b.tolist() == [30, 10, 20]
    assert dropped == {"x_only": [], "y_only": []}
    with pytest.raises(ValueError):
        align_modalities(x.set_axis(["s1", "s1", "s2"]), y)


def test_singular_unregularized_covariance_is_explicit():
    with pytest.raises(ValueError, match="singular"):
        inverse_sqrt(np.ones((2, 2)))
