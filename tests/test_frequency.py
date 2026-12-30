from fgspectra.frequency import FreqModel, ModifiedBlackBody
import numpy as np
from numpy.testing import assert_allclose as aac


def test_bandpass_integration():
    frequency = np.array([[10.0, 20.0, 40.0], [60.0, 90.0, 100.0]])

    transmittance = np.array([[1.0, 2.0, 4.0], [1.0, 3.0, 1.0]])

    class Mock(FreqModel):
        def eval(self, nu=None, par=None):
            if isinstance(nu, list):
                return self.eval_bandpass(nu=nu, par=par)
            return np.ones_like(nu) * np.array(par)[..., np.newaxis]

    mock = Mock()
    nus = list(zip(frequency, transmittance))

    ress = mock(nus, 1)
    refs = [75.0, 80.0]
    for res, ref in zip(refs, ress):
        aac(res, ref)

    ress = mock(nus, np.array([1.0, 2.0]))
    refs = np.array([[75.0, 80.0], [150.0, 160.0]])
    for res, ref in zip(refs, ress):
        aac(res, ref)

    # testing the case with transmittance shape [nchannels, nfreqs, ells]
    transmittance = np.array(
        [[[1.0, 4.0], [2.0, 5.0], [4.0, 6.0]], [[1.0, 4.0], [3.0, 5.0], [1.0, 6.0]]]
    )
    nus = list(zip(frequency, transmittance))

    ress = mock(nus, 1)
    refs = np.array([[75.0, 80.0], [155.0, 190.0]])

    for res, ref in zip(refs, ress):
        aac(res, ref)

    ress = mock(nus, np.array([1.0, 2.0]))
    refs = np.array(
        [
            [[45.0, 60.0], [180.0, 240.0]],
            [[90.0, 180.0], [225.0, 300.0]],
            [[180.0, 60.0], [270.0, 360.0]],
        ]
    )

    for res, ref in zip(refs, ress):
        aac(res, ref)


def test_ell_dependent_bandpass():
    # unevenly spaced frequencies, compared with the explicit integral
    rng = np.random.default_rng(0)
    nu = np.sort(rng.uniform(80.0, 110.0, 12))
    transmittance = rng.uniform(size=(12, 7))
    sed = ModifiedBlackBody()
    pars = {"nu_0": 150.0, "temp": 9.6, "beta": 2.2}
    integrand = sed(nu=nu, **pars)[:, np.newaxis] * transmittance
    dnu = np.diff(nu)[:, np.newaxis]
    ref = np.sum(dnu * (integrand[1:] + integrand[:-1]) / 2, axis=0)
    aac(sed(nu=[[nu, transmittance]], **pars), ref[:, np.newaxis], rtol=1e-13)


def test_bandpass_broadcasting():
    nu = np.array([112.0, 96.0, 90.0])
    sed = ModifiedBlackBody(nu_0=150.0, temp=9.6, beta=2.2)
    rng = np.random.default_rng(123)
    for shape in [(1, 4), (3, 3, 4), (3, 4)]:
        trans = rng.uniform(size=shape)
        y = sed(nu=nu)[:, np.newaxis] * trans
        dx = np.diff(nu).reshape((-1,) + (1,) * (y.ndim - 1))
        ref = ((y[1:] + y[:-1]) * dx / 2).sum(axis=0)
        aac(sed(nu=[[nu, trans]]), ref[..., np.newaxis], rtol=1e-13)
