import numpy as np
import pytest
from numpy.testing import assert_allclose as aac

from fgspectra import cross as fgc


@pytest.mark.parametrize("nell", [2, 3, 20])
@pytest.mark.parametrize("dims", [(), (2,)])
def test_ell_dependent_sed(nell, dims):
    # includes the number of frequencies equal to the number of ells
    rng = np.random.default_rng(1)
    sed_T = rng.normal(size=(nell, 3))
    sed_E = rng.normal(size=(nell, 3))
    cl = rng.normal(size=dims + (nell,))

    def returns(value):
        return lambda **kwargs: value

    auto = fgc.FactorizedCrossSpectrum(returns(sed_T), returns(cl)).eval()
    aac(auto, np.einsum("li,lj,...l->...ijl", sed_T, sed_T, cl), atol=1e-14)
    cross = fgc.FactorizedCrossSpectrumTE(
        returns(sed_T), returns(sed_E), returns(cl)
    ).eval()
    aac(cross, np.einsum("li,lj,...l->...ijl", sed_T, sed_E, cl), atol=1e-14)

    seds = rng.normal(size=(2, nell, 3))
    cls = rng.normal(size=dims + (2, 2, nell))
    correlated = fgc.CorrelatedFactorizedCrossSpectrum(
        returns(seds), returns(cls)
    ).eval()
    aac(correlated, np.einsum("kli,nlj,...knl->...ijl", seds, seds, cls), atol=1e-14)

    # inconsistent number of components
    cls = rng.normal(size=dims + (3, 3, nell))
    with pytest.raises(ValueError):
        fgc.CorrelatedFactorizedCrossSpectrum(returns(seds), returns(cls)).eval()


def test_frequency_axis_is_not_ell():
    sed = np.arange(1.0, 4.0)
    cl = np.arange(1.0, 7.0).reshape(2, 3)
    auto = fgc.FactorizedCrossSpectrum(lambda: sed, lambda: cl)
    aac(auto(), np.einsum("i,j,bl->bijl", sed, sed, cl))

    chromatic = np.arange(9.0).reshape(3, 3)
    cross = fgc.FactorizedCrossSpectrumTE(lambda: sed, lambda: chromatic, lambda: cl)
    aac(cross(), np.einsum("i,lj,bl->bijl", sed, chromatic, cl))

    seds = np.stack([sed, sed**2])
    cls = np.arange(12.0).reshape(2, 2, 3)
    correlated = fgc.CorrelatedFactorizedCrossSpectrum(lambda: seds, lambda: cls)
    aac(correlated(), np.einsum("ki,nj,knl->ijl", seds, seds, cls))


def test_batch_axes():
    rng = np.random.default_rng(1)
    temp = rng.normal(size=(4, 2, 1, 3))
    pol = rng.normal(size=(4, 1, 5, 2))
    cl = rng.normal(size=(5, 4))
    cross = fgc.FactorizedCrossSpectrumTE(lambda: temp, lambda: pol, lambda: cl)
    aac(cross(), np.einsum("l...i,l...j,...l->...ijl", temp, pol, cl), atol=1e-14)
