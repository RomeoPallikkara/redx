"""The template spectra (f_nu), on one logarithmic wavelength grid and at the resolution of each SPHEREx band."""
import functools
import os

import numpy as np

BAND_EDGES = (1.10, 1.64, 2.42, 3.82, 4.42)        # um, between SPHEREx bands 1 to 6
BAND_R = (39.5, 41.3, 40.7, 35.0, 111.5, 127.7)    # resolving power of bands 1 to 6
STEP = 4e-4                                        # dex
GRID = np.arange(np.log10(900.0), np.log10(52000.0), STEP)        # log10 of the wavelength [A]
WAVE = 10.0 ** GRID
Z = 10.0 ** (STEP * np.arange(int(np.log10(8.0) / STEP) + 1)) - 1.0    # redshifts: one step moves a spectrum by STEP
GALAXY_FROM, STAR_FROM = np.searchsorted(WAVE, (1750.0, 7400.0))    # first grid point of the bundled templates

# The average quasar, learned from the SPHEREx spectra of 526 known quasars (docs/method.md).
# Its continuum: wavelength [um], f_nu
CONTINUUM = ((0.100, 0.61), (0.119, 0.77), (0.130, 0.77), (0.145, 0.65), (0.170, 0.89), (0.200, 0.93), (0.230, 1.03),
             (0.260, 1.16), (0.300, 1.22), (0.340, 1.24), (0.370, 1.14), (0.400, 1.13), (0.450, 1.19), (0.525, 1.20),
             (0.560, 1.00), (0.610, 1.11), (0.700, 1.07), (0.770, 1.00), (0.870, 0.98), (0.970, 0.89), (1.150, 0.87),
             (1.350, 0.92), (1.600, 0.97), (2.000, 1.16), (2.600, 1.36), (3.400, 1.59), (4.700, 1.64))
# Its emission lines: label, vacuum wavelength [A], equivalent width [A] over the continuum with typical hot dust. At
# the resolution of SPHEREx, Ly alpha holds N V, C III] holds Al III and Si III], and He I holds Pa gamma.
LINES = (('Lyα', 1220.0, 58.0), ('C IV', 1547.0, 24.0), ('C III]', 1902.0, 13.0), ('Mg II', 2798.8, 15.0),
         ('Hβ', 4862.7, 37.0), ('[O III]', 4995.0, 13.0), ('Hα', 6564.6, 390.0), ('He I', 10870.0, 99.0),
         ('Paβ', 12821.6, 79.0), ('Paα', 18756.1, 75.0))
# Fainter ones, which are not named: Si IV, H gamma, O I with Ca II, [S III] (2), Pa delta, O I, Br gamma, beta, alpha
FAINT_LINES = ((1398.0, 8.0), (4341.7, 12.0), (8480.0, 27.0), (9071.0, 4.0), (9533.0, 7.0), (10030.0, 21.0),
               (11290.0, 13.0), (21661.2, 13.0), (26258.7, 10.0), (40522.6, 10.0))
LINE_WIDTH = 5000.0                                # FWHM of the lines [km/s]
DUST = ((1243.6, 1.0), (600.0, 0.3))               # temperatures [K] of the dust and their shares of the light at 3 um
HOST = 'NGC 4552'                                  # the galaxy that stands for the host galaxies of quasars
STAR_EBV = (0.0, 0.15, 0.4, 0.8, 1.5)
QUASAR_EBV = (-0.05, 0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.3, 1.6)


def in_bands(flux):
    """The spectrum as each band measures it: smoothed with a Gaussian of FWHM wavelength / R."""
    out = []
    for r in BAND_R:
        sigma = 1.0 / (2.3548 * r * STEP * np.log(10.0))
        u = np.arange(-int(4 * sigma) - 1, int(4 * sigma) + 2)
        kernel = np.exp(-0.5 * (u / sigma) ** 2)
        out.append(np.convolve(np.pad(flux, len(u) // 2, mode='edge'), kernel / kernel.sum(), mode='valid'))
    return np.array(out)


def smc_extinction(wavelength):
    """A / E(B-V) of the Small Magellanic Cloud (Pei 1992, Table 4, R_V = 2.93); wavelength in A."""
    x = wavelength / 1e4
    xi = sum(a / ((x / l) ** n + (l / x) ** n + b) for l, a, b, n in (
        (0.042, 185.0, 90.0, 2.0), (0.08, 27.0, 5.50, 4.0), (0.22, 0.005, -1.95, 2.0),
        (9.7, 0.010, -1.95, 2.0), (18.0, 0.012, -1.80, 2.0), (25.0, 0.030, 0.0, 2.0)))
    return xi * (2.93 + 1.0)


def galactic_extinction(wavelength):
    """A / E(B-V) of the Milky Way beyond 0.7 um (Cardelli et al. 1989, R_V = 3.1); wavelength in A."""
    x = 1e4 / wavelength
    y = x - 1.82
    optical = (3.1 * np.polyval((0.32999, -0.77530, 0.01979, 0.72085, -0.02427, -0.50447, 0.17699, 1.0), y)
               + np.polyval((-2.09002, 5.30260, -0.62251, -5.38434, 1.07233, 2.28305, 1.41338, 0.0), y))
    return np.where(x < 1.1, (3.1 * 0.574 - 0.527) * x ** 1.61, optical)


def hot_dust():
    """The dust around an active nucleus, with a flux of 1 at 2 um: a blackbody of 1244 K (Temple et al. 2021) and a
    cooler one, which shows beyond 3 um."""
    flux = 0.0
    for temperature, share in DUST:
        blackbody = WAVE ** -3.0 / np.expm1(1.438776877e8 / (WAVE * temperature))
        flux += share * blackbody / np.interp(3e4, WAVE, blackbody)
    return flux / np.interp(2e4, WAVE, flux)


def _quasar_parts():
    """Continuum, ultraviolet lines, optical and infrared lines, and hot dust of a quasar without reddening.

    The hot dust has the flux of the continuum at 2 um. Transmission blueward of Lyman alpha is 10%."""
    at, flux = np.transpose(CONTINUUM)
    continuum = np.interp(GRID, np.log10(at * 1e4), flux)
    dust = hot_dust() * np.interp(2e4, WAVE, continuum)
    lines = np.zeros(len(WAVE))
    for rest, width in [line[1:] for line in LINES] + list(FAINT_LINES):
        sigma = rest * LINE_WIDTH / 299792.458 / 2.3548
        profile = np.exp(-0.5 * ((WAVE - rest) / sigma) ** 2) / (sigma * np.sqrt(2.0 * np.pi))
        lines += width * np.interp(rest, WAVE, continuum + 2.0 * dust) * profile
    igm = np.where(WAVE < 912.0, 0.0, np.where(WAVE < 1215.67, 0.10, 1.0))
    ultraviolet = WAVE < 3500.0
    return [continuum * igm, np.where(ultraviolet, lines, 0.0) * igm, np.where(ultraviolet, 0.0, lines), dust]


@functools.cache
def quasars():
    """The parts of a quasar at each reddening: [E(B-V), part, band, wavelength]. The fifth part is the host galaxy,
    with the flux of the unreddened continuum at 1 um."""
    parts = _quasar_parts()
    names, spectra = galaxies()
    host = spectra[list(names).index(HOST)]
    host = host * np.interp(1e4, WAVE, parts[0]) / np.interp(1e4, WAVE, host[0])
    return np.array([[in_bands(p * 10.0 ** (-0.4 * smc_extinction(WAVE) * ebv)) for p in parts] + [host]
                     for ebv in QUASAR_EBV])


@functools.cache
def _bundled():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'templates.npz')
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


@functools.cache
def galaxies():
    """Names and spectra [galaxy, band, wavelength] of the 129 galaxies observed by Brown et al. (2014), with a flux of
    1 at 2 um."""
    d = _bundled()
    pad = np.zeros(GALAXY_FROM)
    return d['galaxy_names'], np.array([in_bands(np.r_[pad, f] / np.interp(2e4, WAVE[GALAXY_FROM:], f))
                                        for f in d['galaxy_flux'].astype(float)])


@functools.cache
def stars():
    """Types of the 50 stars, and their spectra behind each amount of Galactic dust [E(B-V) x star, wavelength], already
    at the resolution of SPHEREx."""
    d = _bundled()
    flux = np.pad(d['star_flux'].astype(float), ((0, 0), (STAR_FROM, 0)))
    dust = 10.0 ** (-0.4 * np.outer(STAR_EBV, galactic_extinction(np.maximum(WAVE, 7000.0))))
    return d['star_names'], np.concatenate([flux * row for row in dust])
