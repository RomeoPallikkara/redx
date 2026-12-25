"""Science: templates, fit, and the class and redshift of simulated spectra."""
import re

import numpy as np
import pytest
from astropy import constants, units
from simulate import simulate, template

from redx import core, templates
from redx.core import classify_spectrum
from redx.fit import ACTIVE, MIXES, ONE_POINT, PLAIN, Fit, GalaxyFit, QuasarFit, StarFit
from redx.reader import Spectrum
from redx.templates import GRID, LINES, QUASAR_EBV, WAVE, Z, galaxies, hot_dust, in_bands, quasars, stars


def classify(name, z=0.0, **kw):
    return classify_spectrum(Spectrum(*simulate(name, z, **kw)))


# --- templates ------------------------------------------------------------------------------------------------------

def test_library():
    assert quasars().shape == (13, 5, 6, len(GRID)) and galaxies()[1].shape == (129, 6, len(GRID))
    assert stars()[1].shape == (5 * 50, len(GRID)) and len(set(galaxies()[0])) == 129
    for flux in (quasars(), galaxies()[1], stars()[1]):
        assert np.isfinite(flux).all() and flux.min() >= 0


@pytest.mark.parametrize('band,at,resolving_power', [(0, 0.9, 39), (1, 1.3, 41), (2, 2.0, 41), (3, 3.0, 35), (4, 4.0, 112),
                                                     (5, 4.7, 128)])     # Explanatory Supplement v2.1, Table 2
def test_resolution_of_each_band(band, at, resolving_power):
    spike = np.zeros(len(GRID))
    spike[np.argmin(np.abs(GRID - np.log10(at * 1e4)))] = 1.0
    line = templates.in_bands(spike)[band]
    x = GRID * np.log(10.0)
    width = 2.3548 * np.sqrt(np.sum(line * x ** 2) - np.sum(line * x) ** 2)                            # FWHM / wavelength
    assert np.isclose(line.sum(), 1.0) and np.isclose(1 / width, resolving_power, rtol=0.02)
    assert np.searchsorted(templates.BAND_EDGES, at) == band


def planck(lam, t):
    """f_nu of a blackbody, 1 at 3 um."""
    h_c_k = (constants.h * constants.c / constants.k_B).to_value(units.AA * units.K)
    return (3e4 / lam) ** 3 * np.expm1(h_c_k / (3e4 * t)) / np.expm1(h_c_k / (lam * t))


def hot(lam):
    """Both kinds of hot dust, 1 at 2 um."""
    return (planck(lam, 1243.6) + 0.3 * planck(lam, 600.0)) / (planck(2e4, 1243.6) + 0.3 * planck(2e4, 600.0))


def test_average_quasar_seen_through_the_bandpass():
    """The tables of the continuum and the lines, integrated over the bandpass of each measurement, give the same flux."""
    points = np.array(templates.CONTINUUM)
    continuum = lambda lam: np.interp(np.log(lam / 1e4), np.log(points[:, 0]), points[:, 1])
    lam = np.geomspace(1300, 9000, 40000)
    flux = continuum(lam)
    for rest, width in [line[1:] for line in LINES] + list(templates.FAINT_LINES):
        sigma = rest * templates.LINE_WIDTH / 299792.458 / 2.3548
        base = continuum(rest) + 2.0 * hot(rest) * continuum(2e4)                                # with typical hot dust
        flux += width * base * np.exp(-0.5 * ((lam - rest) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    at = np.linspace(0.8, 2.8, 60)
    r = np.array([39.5, 41.3, 40.7, 35.0])[np.searchsorted((1.10, 1.64, 2.42), at)]
    w = np.exp(-0.5 * (np.log(lam * 3.5 / at[:, None] / 1e4) * 2.3548 * r[:, None]) ** 2) * np.gradient(np.log(lam))
    assert np.allclose(np.sum(w * flux, 1) / np.sum(w, 1) / template('quasar', 2.5, at, dust=0.0), 1.0, atol=0.01)


def test_quasar_parts():
    continuum, uv, optical, dust, host = (p[0] for p in quasars()[QUASAR_EBV.index(0.0)])
    at = lambda part, lam: np.interp(lam, WAVE, part)
    assert np.isclose(at(dust, 2e4), at(continuum, 2e4), rtol=0.01) and np.isclose(at(host, 1e4), at(continuum, 1e4), rtol=0.02)
    assert at(continuum + uv, 1100) / at(continuum + uv, 1300) < 0.2                                  # Lyman-alpha forest
    assert at(uv, 6565) == 0 and at(uv, 2800) > 0 and at(optical, 2800) == 0 and at(optical, 6565) > at(continuum, 6565)
    for lam in (1e4, 1.5e4, 3e4, 4.5e4):
        assert np.isclose(at(dust, lam) / at(dust, 2e4), hot(lam), rtol=0.01)
        assert np.isclose(at(hot_dust(), lam), hot(lam), rtol=0.01)
    assert np.allclose([at(galaxy[2], 2e4) for galaxy in galaxies()[1]], 1.0, atol=0.05)              # both 1 at 2 um


def test_emission_lines_have_their_wavelengths():
    vacuum = {'Lyα': 1215.67, 'C IV': 1549.06, 'C III]': 1908.73, 'Mg II': 2798.75, 'Hβ': 4862.68, '[O III]': 5008.24,
              'Hα': 6564.61, 'He I': 10833.3, 'Paβ': 12821.6, 'Paα': 18756.1}
    assert [name for name, _, _ in LINES] == list(vacuum)
    for name, rest, _ in LINES:
        assert abs(rest / vacuum[name] - 1) < 0.004, name                                    # blends are a little off


def test_extinction():
    a_b, a_v = templates.smc_extinction(4400.0), templates.smc_extinction(5500.0)
    assert np.isclose(a_b, 3.93, rtol=0.05) and np.isclose(a_v, 2.93, rtol=0.05)                      # A_B = R_V + 1
    a = templates.galactic_extinction(np.array([9000.0, 12500.0, 16000.0, 22000.0])) / 3.1
    assert np.allclose(a, (0.479, 0.282, 0.190, 0.114), atol=0.002)          # I, J, H, K: Cardelli et al. (1989), Table 3


# --- fit ------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('fit,name,z,kw', [(QuasarFit, 'quasar', 2.0, {}), (GalaxyFit, 'NGC 3310', 0.8, {}),
                                           (GalaxyFit, 'NGC 4387', 0.03, dict(nucleus=0.8)), (StarFit, 'T5', 0.0, {}),
                                           (QuasarFit, 'quasar', 0.3, dict(host=3.0))])
def test_chi_square_is_that_of_the_model(fit, name, z, kw):
    spec = Spectrum(*simulate(name, z, **kw))
    f = fit(spec)
    chi2 = np.sum(((spec.flux - f.model(spec.wavelength)) / spec.error) ** 2)
    cost = ACTIVE if 'nucleus' in kw else 0.0                                                        # of hot dust in a galaxy
    assert np.isclose(f.chi2 - cost, chi2) and np.isclose(f.search()[f.best, f.step], f.chi2, rtol=0.015)
    assert abs(f.z - z) < 0.01 * (1 + z) and chi2 < 1.2 * len(spec)
    dark = fit(Spectrum(spec.wavelength, -spec.flux, spec.error))                                # no negative templates
    assert np.isclose(dark.chi2, np.sum((spec.flux / spec.error) ** 2))


def direct_fit(spec, step, x, dust):
    """Least squares of a spectrum x [band, grid] with each amount of hot dust from 0 to 8, without the code of redx.fit:
    chi-square and model for each amount."""
    band, at = np.searchsorted(templates.BAND_EDGES, spec.wavelength), np.log10(spec.wavelength * 1e4 / (1 + Z[step]))
    x, dust = (np.choose(band, [np.interp(at, GRID, row) for row in t]) for t in (x, dust))
    m = x + np.linspace(0.0, 8.0, 801)[:, None] * dust
    m *= (np.sum(spec.flux * m / spec.error ** 2, 1) / np.sum((m / spec.error) ** 2, 1))[:, None]
    return np.sum(((spec.flux - m) / spec.error) ** 2, 1), m


def test_quasar_fit_is_the_best_one_at_every_redshift():
    """The sums by Fourier transform give the least squares of a direct fit with free dust between 0 and 8."""
    spec = Spectrum(*simulate('quasar', 2.0, dust=2.0, ebv=0.1))
    chi2 = QuasarFit(spec).search()
    for uv, optical, host, e, step in ((1.0, 1.0, 0.0, 3, 1193), (1.0, 2.0, 0.0, 1, 1193), (2.0, 0.5, 0.0, 9, 700),
                                       (0.0, 2.0, 0.0, 2, 2000), (1.0, 1.0, 3.0, 4, 300), (0.0, 0.5, 1.0, 0, 200)):
        continuum, uv_lines, optical_lines, dust, stars_ = quasars()[e]
        x = continuum + uv * uv_lines + optical * optical_lines + host * stars_
        found = chi2[MIXES.index((uv, optical, host)) * len(QUASAR_EBV) + e - PLAIN, step]
        assert np.isclose(found, direct_fit(spec, step, x, dust)[0].min(), rtol=0.015), (uv, optical, host, e, step)


def test_hot_dust_in_galaxies():
    """Free hot dust between 0 and 8 at z < 0.5 only, which costs 10 in chi-square; at every redshift it is the best."""
    spec = Spectrum(*simulate('NGC 4387', 0.03, nucleus=6.0))
    chi2, n = GalaxyFit(spec).search(), len(galaxies()[0])
    assert chi2.shape[0] == 2 * n and np.isinf(chi2[n:, Z > 0.501]).all() and np.isfinite(chi2[n:, Z < 0.499]).all()
    for k, step in ((list(galaxies()[0]).index('NGC 4387'), np.searchsorted(Z, 0.03)), (5, 300), (100, 0)):
        direct, _ = direct_fit(spec, step, galaxies()[1][k], in_bands(hot_dust()))
        assert np.isclose(chi2[n + k, step], direct.min() + ACTIVE, rtol=0.01) and np.isclose(chi2[k, step], direct[0], rtol=0.01)


def test_evidence_is_over_a_quasar_without_lines_at_the_same_redshift():
    spec = Spectrum(*simulate('quasar', 1.4, snr=8, dust=3.0))          # without lines, z = 1.43 would fit better
    fit = QuasarFit(spec)
    fits = [direct_fit(spec, fit.step, parts[0], parts[3]) for parts in quasars()]                    # each reddening
    chi2, models = min(fits, key=lambda x: x[0].min())
    saved = (spec.flux - models[np.argmin(chi2)]) ** 2 - (spec.flux - fit.model(spec.wavelength)) ** 2
    assert np.isclose(fit.evidence(), np.minimum(saved / spec.error ** 2 / fit.scale, ONE_POINT).sum(), rtol=0.01)


def test_redshift_ranges():
    spec = Spectrum(*simulate('NGC 3310', 0.8, snr=0.1))
    quasar, galaxy = QuasarFit(spec).probability, GalaxyFit(spec).probability
    assert quasar[Z < 0.149].sum() == 0 and quasar[(Z > 0.151) & (Z < 0.3)].sum() > 0 and quasar[Z > 6.9].sum() > 0
    assert galaxy[Z > 3.001].sum() == 0 and galaxy[(Z > 2.7) & (Z < 2.999)].sum() > 0 and galaxy[Z < 0.1].sum() > 0


def test_interval_holds_68_percent():
    fit, k = Fit.__new__(Fit), np.arange(len(Z))
    fit.step, fit.probability = 1000, np.exp(-((k - 1000) / 50.0) ** 2) + 0.5 * np.exp(-((k - 2000) / 50.0) ** 2)
    lo, hi = np.searchsorted(Z, fit.interval())                                       # its square root is a Gaussian of 50
    assert abs(1000 - lo - 49.7) < 1.5 and abs(hi - 1000 - 49.7) < 1.5


def test_interval_does_not_shrink_when_errors_are_underestimated():
    w, f, e = simulate('quasar', 2.5, snr=5)
    right, small = (QuasarFit(Spectrum(w, f, error)) for error in (e, e / 4))
    width = lambda fit: np.subtract(*fit.interval()[::-1])
    assert small.chi2 / (len(small.spec) - 4) > 10 and np.isclose(width(small), width(right), rtol=0.2)


# --- classes and redshifts ------------------------------------------------------------------------------------------

@pytest.mark.parametrize('z,kw', [(0.4, {}), (1.4, {}), (3.2, dict(ebv=0.1)), (4.6, dict(dust=2.5)), (6.4, {}),
                                  (2.2, dict(ebv=1.0, dust=3.0)), (2.0, dict(lines=0.6)), (5.0, dict(lines=2.0)),
                                  (4.4, dict(uv_lines=0.0))])
def test_quasar(z, kw):
    r = classify('quasar', z, **kw)
    assert (r['class'], r['quality'], r['note']) == ('qso', 'secure', '')
    assert abs(r['z'] - z) / (1 + z) < 0.005 and r['z_lo'] < r['z'] < r['z_hi']
    if 'uv_lines' in kw:
        assert MIXES[(PLAIN + r.fit.best) // len(QUASAR_EBV)] == (0.0, 1.0, 0.0)


def test_quasar_interval_contains_the_redshift():
    z = np.linspace(1.6, 5.4, 30)
    found = [(r, zi) for i, zi in enumerate(z) for r in [classify('quasar', zi, snr=4, seed=i)] if r['class'] == 'qso']
    assert len(found) >= 25 and np.mean([r['z_lo'] <= zi <= r['z_hi'] for r, zi in found]) > 0.68


@pytest.mark.parametrize('name,z', [('NGC 3310', 0.8), ('NGC 4387', 0.4), ('NGC 3690', 0.3), ('NGC 4387', 0.05), ('NGC 6240', 1.7)])
def test_galaxy(name, z):
    r = classify(name, z)
    assert (r['class'], r['quality'], r['note']) == ('galaxy', 'secure', '')
    assert abs(r['z'] - z) / (1 + z) < 0.01 and 0.007 * (1 + z) < r['z_hi'] - r['z_lo'] < 0.05 * (1 + z)


@pytest.mark.parametrize('nucleus,quality', [(0.5, 'secure'), (1.5, 'probable'), (4.0, 'probable')])
def test_galaxy_with_an_active_nucleus(nucleus, quality):
    """It is not taken for a quasar, but the more hot dust it has, the more it looks like one."""
    r = classify('NGC 4387', 0.03, nucleus=nucleus)
    assert (r['class'], r['quality']) == ('galaxy', quality) and r.fit.active
    assert abs(r['z'] - 0.03) < 0.02 and not classify('NGC 4387', 0.03).fit.active
    assert quality == 'secure' or re.fullmatch(r'a quasar at z = 0\.1\d is also possible', r['note'])


@pytest.mark.parametrize('z,host,kw', [(0.2, 3.0, {}), (0.3, 1.0, {}), (0.4, 1.0, dict(ebv=0.3)), (0.45, 0.0, {})])
def test_quasar_in_a_bright_galaxy(z, host, kw):
    r = classify('quasar', z, host=host, **kw)
    assert (r['class'], r['quality']) == ('qso', 'secure') and abs(r['z'] - z) < 0.01 * (1 + z)
    assert (MIXES[(PLAIN + r.fit.best) // len(QUASAR_EBV)][2] > 0) == (host > 0)


@pytest.mark.parametrize('name', ['M9', 'L2', 'L5', 'T5', 'Y0', '3500 K', '5000 K', '7000 K', '12500 K'])
def test_star(name):
    r = classify(name)
    assert (r['class'], r['quality'], r['note']) == ('star', 'secure', '') and np.isnan(r['z'])
    found = str(stars()[0][r.fit.best % len(stars()[0])])
    if name.endswith(' K'):
        t = float(name[:-2])
        assert abs(float(found[:-2]) - t) <= 0.35 * t if t > 1e4 else abs(float(found[:-2]) - t) <= 500
    else:
        assert found == name


def test_noise_is_never_classified():
    for seed in range(20):
        rng = np.random.default_rng(seed)
        r = classify_spectrum(Spectrum(rng.uniform(0.76, 5.0, 240), rng.normal(0, 1, 240), np.ones(240)))
        assert (r['class'], r['quality'], r['note'], r.fit) == ('inconclusive', '', 'too noisy', None) and np.isnan(r['z'])


def test_flux_units_do_not_matter():
    w, f, e = simulate('quasar', 2.5)
    a, b = classify_spectrum(Spectrum(w, f, e)), classify_spectrum(Spectrum(w, 1e-20 * f, 1e-20 * e))
    assert a['z'] == b['z'] and np.isclose(a.fit.chi2, b.fit.chi2)


@pytest.mark.parametrize('factor', [3.0, 12.0, 1000.0, -5.0])
def test_one_bad_measurement_changes_nothing(factor):
    w, f, e = simulate('quasar', 2.5)
    for k in (0, 40, 259):
        bad = f.copy()
        bad[k] *= factor
        r = classify_spectrum(Spectrum(w, bad, e))
        assert r['quality'] == 'secure' and abs(r['z'] - 2.5) < 0.03
        assert set(w) - set(r.used.wavelength) == {w[k]}


def test_good_measurements_are_all_used():
    for name, z in (('quasar', 4.9), ('NGC 3310', 0.3), ('T5', 0.0)):
        assert len(classify(name, z, snr=60).used) == 260
    w, f, e = simulate('NGC 3310', 0.3, snr=60)
    f[100] *= 1.12                                                      # 7 sigma, but well within what templates miss
    assert len(classify_spectrum(Spectrum(w, f, e)).used) == 260


def test_spectrum_that_no_template_fits():
    w = np.sort(np.random.default_rng(5).uniform(0.76, 5.0, 260))
    r = classify_spectrum(Spectrum(w, np.where(w < 2.0, 100.0, 300.0), np.full(260, 5.0)))
    assert (r['class'], r['note']) == ('inconclusive', 'no template fits')


# --- the rules -----------------------------------------------------------------------------------------------------

def test_a_quasar_needs_emission_lines():
    r = classify('quasar', 2.4, lines=0.0)
    assert r['class'] == 'inconclusive' and re.fullmatch(r'maybe a quasar at z = \d\.\d\d, but no clear emission lines', r['note'])
    assert np.isnan(r['z']) and r.fit.name == 'qso' and r.fit.evidence() < 0


def test_a_quasar_without_clear_lines_is_accepted_if_nothing_speaks_against_it(monkeypatch):
    """No other class or redshift fits almost as well, the fit is good, and the lines do not make it worse."""
    accepted = ('qso', 'probable', 'no clear emission lines')
    get = lambda: (lambda r: (r['class'], r['quality'], r['note']))(classify('quasar', 2.4, lines=0.5))
    evidence = classify('quasar', 2.4, lines=0.5).fit.evidence()
    monkeypatch.setattr(core, 'EVIDENCE', (1.1 * evidence, 1.2 * evidence, 1.3 * evidence))
    assert get() == accepted
    for name, value in (('MARGIN', 1e9), ('OTHER_Z', 0.0), ('POOR_FIT', 0.01)):
        with monkeypatch.context() as m:
            m.setattr(core, name, value)
            assert get()[0] == 'inconclusive' and get()[2].startswith('maybe a quasar at z = 2.4'), name
    assert get() == accepted
    monkeypatch.setattr(QuasarFit, 'evidence', lambda self: -0.1)
    assert get()[0] == 'inconclusive'


def galaxy_that_fits(better, z, active=False):
    """Stands for GalaxyFit: a galaxy whose chi-square is lower than that of the best quasar by `better`."""
    class Rival(Fit):
        name = kind = 'galaxy'

        def __init__(self, used):
            quasar = QuasarFit(used)
            self.spec, self.chi2, self.scale, self.model = used, quasar.chi2 - better, 1.0, quasar.model
            self.probability, self.step = quasar.probability, quasar.step
    Rival.z, Rival.active = z, active
    return Rival


def test_in_doubt_the_emission_lines_decide(monkeypatch):
    """A galaxy or star that fits less than 10 better than a quasar with clear lines is only mentioned in the note."""
    spec = Spectrum(*simulate('quasar', 2.4))
    evidence = QuasarFit(spec).evidence()

    def answer(better):
        monkeypatch.setattr(core, 'GalaxyFit', galaxy_that_fits(better, 0.7))
        r = classify_spectrum(spec)
        return r['class'], r['quality'], r['note']
    assert answer(9.0) == ('qso', 'probable', 'a galaxy at z = 0.70 is also possible')
    assert answer(11.0)[0] == 'galaxy'
    monkeypatch.setattr(core, 'EVIDENCE', (evidence + 1, evidence + 2, evidence + 3))
    assert answer(9.0)[:2] == ('galaxy', 'probable') and answer(9.0)[2].startswith('a quasar at z = 2.4')


def test_an_active_galaxy_at_the_same_redshift_confirms_a_quasar_with_faint_lines(monkeypatch):
    spec = Spectrum(*simulate('quasar', 2.4))
    evidence = QuasarFit(spec).evidence()
    monkeypatch.setattr(core, 'EVIDENCE', (evidence + 1, evidence + 2, evidence + 3))                              # too faint by themselves

    def answer(better=9.0, z=2.5, active=True, **changes):
        with monkeypatch.context() as m:
            m.setattr(core, 'GalaxyFit', galaxy_that_fits(better, z, active))
            for name, value in changes.items():
                m.setattr(QuasarFit if name == 'evidence' else core, name, value)
            r = classify_spectrum(spec)
        return r['class'], r['quality'], r['note']
    quasar = ('qso', 'probable', 'a galaxy at z = 2.50 is also possible')
    assert answer() == answer(better=-9.0) == quasar
    assert answer(better=60.0) == quasar and answer(better=100.0)[0] == 'galaxy'                         # up to 1.5 times better
    for change in (dict(z=2.7), dict(active=False), dict(CLEAR_Z=0.0), dict(evidence=lambda self: -0.1)):
        assert answer(**change)[0] == 'galaxy', change


def test_one_bad_measurement_does_not_pass_for_an_emission_line():
    """Unless the noise at the other lines happens to agree with it: 1 of these 30."""
    clear = 0
    for seed in range(30):
        w, f, e = simulate('quasar', 2.4, snr=5, lines=0.0, seed=seed)
        k = np.argmin(np.abs(w - 0.6565 * 3.4))
        f[k] += 6 * e[k]
        clear += QuasarFit(Spectrum(w, f, e)).evidence() > core.EVIDENCE[0]
    assert clear <= 2


def test_weak_lines_are_never_secure(monkeypatch):
    r = classify('quasar', 2.4)
    monkeypatch.setattr(core, 'EVIDENCE', (0.9 * r.fit.evidence(), 1.1 * r.fit.evidence(), np.inf))
    r = classify('quasar', 2.4)
    assert (r['class'], r['quality'], r['note']) == ('qso', 'probable', 'weak emission lines')


def test_one_measurement_counts_little_as_an_emission_line():
    w, f, e = simulate('quasar', 2.4, lines=0.0)
    f[np.argmin(np.abs(w - 0.6565 * 3.4))] *= 3.0                                      # 40 sigma
    fit = QuasarFit(Spectrum(w, f, e)).at(np.searchsorted(Z, 2.4))
    assert fit.evidence() <= ONE_POINT <= core.EVIDENCE[0]


def test_poor_fit_is_secure_only_with_strong_emission_lines(monkeypatch):
    monkeypatch.setattr(core, 'POOR_FIT', 0.01)
    quasar = classify('quasar', 2.4)
    assert quasar.fit.evidence() > core.EVIDENCE[2] and (quasar['quality'], quasar['note']) == ('secure', '')
    monkeypatch.setattr(core, 'EVIDENCE', (*core.EVIDENCE[:2], 1.1 * quasar.fit.evidence()))
    for r in (classify('quasar', 2.4), classify('NGC 3310', 0.8), classify('T5')):
        assert (r['quality'], r['note']) == ('probable', 'poor fit')


def test_no_template_fits(monkeypatch):
    """The limit is that of the best class. A galaxy needs a better fit, because its redshift rests on it."""
    spectra = {'star': ('T5', 0.0), 'galaxy': ('NGC 3310', 0.8), 'qso': ('quasar', 2.4)}
    spectra = {name: Spectrum(*simulate(*source)) for name, source in spectra.items()}
    results = {name: classify_spectrum(s) for name, s in spectra.items()}
    assert all(r['class'] == name for name, r in results.items()) and core.NO_FIT['galaxy'] < core.NO_FIT['qso']
    for name in results:
        monkeypatch.setattr(core, 'NO_FIT', {**dict.fromkeys(core.NO_FIT, 100.0), name: 0.01})
        now = [classify_spectrum(s) for s in spectra.values()]
        assert [x['note'] == 'no template fits' for x in now] == [n == name for n in results]
        assert [x['class'] == 'inconclusive' for x in now] == [n == name for n in results]


def test_noisy_spectrum_can_only_be_a_quasar(monkeypatch):
    monkeypatch.setattr(core, 'LOW_SNR', 1e3)
    assert classify('quasar', 2.5)['class'] == 'qso'
    assert all((r['class'], r['note']) == ('inconclusive', 'too noisy') for r in (classify('L5'), classify('NGC 3310', 0.8)))


def test_nearby_galaxy_that_could_be_a_star():
    r = classify('NGC 4387', 0.005, snr=4)
    assert (r['class'], r['quality']) == ('star', 'probable')
    assert re.fullmatch(r'a galaxy at z = 0\.0\d is also possible', r['note'])
    assert classify('NGC 4387', 0.005, snr=80)['class'] == 'galaxy'


def test_other_class_that_fits_almost_as_well(monkeypatch):
    fits = core._fit(Spectrum(*simulate('L5')))[1]
    best, second, third = sorted(fits, key=lambda fit: fit.chi2)
    monkeypatch.setattr(core, 'MARGIN', ((second.chi2 + third.chi2) / 2 - best.chi2) / best.scale)
    r = classify('L5')
    assert (r['class'], r['quality'], r['note']) == ('star', 'probable', f'{second.what} is also possible')
    assert second.name == 'galaxy' and third.name == 'qso'


def test_galaxy_with_hot_dust_against_a_quasar(monkeypatch):
    """Quasars have hot dust, too. If a galaxy with it fits little better than a quasar, the emission lines decide."""
    r = classify('NGC 4387', 0.03, nucleus=0.5)
    quasar = QuasarFit(r.used)
    assert (r['class'], r['quality']) == ('galaxy', 'secure') and quasar.chi2 > core.RIVAL * r.fit.chi2
    monkeypatch.setattr(core, 'RIVAL', 1.1 * quasar.chi2 / r.fit.chi2)
    for clear in (False, True):
        monkeypatch.setattr(core, 'EVIDENCE', (quasar.evidence() + (-1.0 if clear else 1.0), 15.0, 30.0))
        monkeypatch.setattr(core, 'NO_FIT', dict.fromkeys(core.NO_FIT, 100.0))
        now = classify('NGC 4387', 0.03, nucleus=0.5)
        fits = [('galaxy', r.fit.z), ('quasar', quasar.z)]
        (_, z), (other, other_z) = fits[::-1] if clear else fits
        assert (now['class'], now['quality'], now['z']) == ('qso' if clear else 'galaxy', 'probable', z)
        assert now['note'] == f'a {other} at z = {other_z:.2f} is also possible'
    monkeypatch.setattr(core, 'RIVAL', 1e9)
    assert classify('NGC 3310', 0.8)['quality'] == 'secure'                                    # this one has no hot dust


def test_other_redshift_that_fits_almost_as_well(monkeypatch):
    monkeypatch.setattr(core, 'OTHER_Z', 0.0)
    r = classify('NGC 4387', 0.4)
    assert (r['class'], r['quality'], r['note']) == ('galaxy', 'probable', f'z = {r.other.z:.2f} is also possible')
    assert abs(r.other.z - r['z']) > 0.05 * (1 + r['z']) and abs(r['z'] - 0.4) < 0.01
    spec = r.used
    chi2 = np.sum(((spec.flux - r.other.model(spec.wavelength)) / spec.error) ** 2)
    assert chi2 > r.fit.chi2


def test_note_on_another_redshift_follows_the_probability():
    results = [classify('NGC 3310', 0.8, snr=3, seed=seed) for seed in range(12)]
    far = [r.fit.probability[np.abs(Z - r['z']) > 0.05 * (1 + r['z'])].sum() for r in results]
    assert {r['class'] for r in results} == {'galaxy'} and 0 < sum(p > 0.05 for p in far) < 12
    assert [r['note'].startswith('z = ') for r in results] == [p > 0.05 for p in far]


def test_underestimated_errors_do_not_make_a_result_secure(monkeypatch):
    w, f, e = simulate('L5')
    best, second = sorted(fit.chi2 for fit in core._fit(Spectrum(w, f, e))[1])[:2]
    monkeypatch.setattr(core, 'MARGIN', 1.3 * (second - best))
    monkeypatch.setattr(QuasarFit, 'evidence', lambda self: 0.0)
    assert [classify_spectrum(Spectrum(w, f, error))['quality'] for error in (e, e / 4)] == ['probable', 'probable']


@pytest.mark.parametrize('name,z,snr', [('quasar', 2.5, 30), ('quasar', 2.5, 0.3), ('NGC 3310', 0.8, 30), ('L5', 0, 30),
                                        ('L5', 0, 0.3), ('4000 K', 0, 2), ('NGC 4387', 0.01, 3)])
def test_every_result_is_explained(name, z, snr):
    r = classify(name, z, snr=snr)
    assert tuple(r) == core.COLUMNS
    if r['class'] == 'inconclusive':
        assert r['note'] and r['quality'] == '' and np.isnan(r['z']) and np.isnan(r['z_lo'])
    else:
        assert r['quality'] == ('probable' if r['note'] else 'secure') and r.fit is not None
        assert np.isfinite(r['z']) == (r['class'] != 'star')


def test_too_few_measurements():
    r = classify_spectrum(Spectrum(np.linspace(1, 2, 8), np.ones(8), np.ones(8)))
    assert (r['class'], r['note']) == ('inconclusive', 'usable measurements in only 8 of the 102 channels')
