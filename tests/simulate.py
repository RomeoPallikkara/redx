"""Simulated spectra for the tests."""
import numpy as np

from redx.templates import BAND_EDGES, GRID, QUASAR_EBV, galaxies, hot_dust, in_bands, quasars, stars


def template(name, z, wavelength, lines=1.0, dust=1.0, ebv=0.0, nucleus=0.0, uv_lines=1.0, host=0.0):
    """f_nu of a galaxy or star template, or of a 'quasar', at redshift z as SPHEREx measures it. `nucleus` is the hot
    dust in a galaxy, relative to its flux at 2 um. Interpolated independently of redx.fit."""
    if name == 'quasar':
        continuum, uv, optical, hot, stars_ = quasars()[QUASAR_EBV.index(ebv)]
        flux = continuum + lines * (uv_lines * uv + optical) + dust * hot + host * stars_
    elif name in galaxies()[0]:
        flux = galaxies()[1][list(galaxies()[0]).index(name)] + nucleus * in_bands(hot_dust())
    else:
        flux = [stars()[1][list(stars()[0]).index(name)]] * 6
    x = np.log10(wavelength * 1e4 / (1 + z))
    return np.choose(np.searchsorted(BAND_EDGES, wavelength), [np.interp(x, GRID, f) for f in flux])


def simulate(name, z=0.0, snr=20.0, n=260, seed=1, **kw):
    """Wavelength, flux and error of n measurements of a template, each with this signal-to-noise ratio."""
    rng = np.random.default_rng(seed)
    wavelength = np.sort(rng.uniform(0.76, 5.0, n))
    flux = template(name, z, wavelength, **kw)
    flux *= 100.0 / np.median(flux)
    error = np.full(n, 100.0 / snr)
    return wavelength, flux + rng.normal(0, error), error
