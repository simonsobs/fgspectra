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
