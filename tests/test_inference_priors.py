import numpy as np
import pytest

from svvar.inference.priors import (TRANSFORMS, to_natural, to_unconstrained, log_jacobian,
                                    paper_prior, normal)
from svvar.model.svjl import PAPER_PARAMS, PARAM_NAMES


@pytest.mark.parametrize("kind", TRANSFORMS)
def test_transform_roundtrip_and_jacobian(kind):
    z = np.linspace(-3, 3, 13)
    x = to_natural(kind, z)
    assert np.allclose(to_unconstrained(kind, x), z)
    h = 1e-6
    fd = (to_natural(kind, z + h) - to_natural(kind, z - h)) / (2 * h)
    assert np.allclose(log_jacobian(kind, z), np.log(np.abs(fd)), atol=1e-6)


def test_paper_prior_order_and_truth():
    space = paper_prior()
    assert space.names == PARAM_NAMES
    theta = PAPER_PARAMS.to_array()
    z = space.to_unconstrained(theta)
    assert np.allclose(space.to_natural(z), theta)
    assert np.isfinite(space.log_prior_z(z))


def test_normal_is_parametrised_by_variance():
    assert normal(0.0, 10.0).dist.std() == pytest.approx(np.sqrt(10.0))


def test_prior_rejects_outside_support():
    space = paper_prior()
    theta = PAPER_PARAMS.to_array()
    theta[PARAM_NAMES.index("sigma_eta")] = -0.1
    assert space.log_prior(theta) == -np.inf
