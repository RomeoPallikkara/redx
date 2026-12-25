"""Least-squares fits of the templates to a spectrum, at every redshift."""
import copy
import functools

import numpy as np

from .templates import BAND_EDGES, GRID, QUASAR_EBV, STEP, Z, galaxies, hot_dust, in_bands, quasars, stars

QUASAR_Z = np.searchsorted(Z, 0.15)        # quasars from z = 0.15, where H alpha enters the SPHEREx range, to 7
GALAXY_Z = np.searchsorted(Z, 3.0)         # galaxies from z = 0 to 3
ACTIVE_Z = np.searchsorted(Z, 0.5)         # galaxies below z = 0.5 may have hot dust from an active nucleus,
ACTIVE = 10.0                              # if this lowers chi-square by more than 10
# What a quasar is made of: strengths of the ultraviolet lines and of the optical and infrared ones, relative to the
# template, and light of the host galaxy, relative to the continuum at 1 um. The first ones have no lines.
UV_LINES, OPTICAL_LINES, HOSTS = (0.0, 1.0, 2.0), (0.5, 1.0, 2.0), (0.0, 1.0, 3.0)
MIXES = tuple((uv, optical, host) for uv, optical in
              ((0.0, 0.0), *((uv, optical) for uv in UV_LINES for optical in OPTICAL_LINES)) for host in HOSTS)
PLAIN = len(HOSTS) * len(QUASAR_EBV)       # number of templates without lines
HOST_Z = np.searchsorted(Z, 0.5)           # the host galaxy is included below z = 0.5
MAX_DUST = 8.0                              # hot dust relative to the galaxy, or the quasar's continuum, at 2 um
ONE_POINT = 9.0                                             # what one measurement can count for emission lines
N = 4608                                                    # length of the Fourier transforms


def _locate(wavelength):
    """Band, grid point and fraction of the way to the next grid point of each wavelength [um]."""
    x = (np.log10(wavelength * 1e4) - GRID[0]) / STEP
    i = np.floor(x).astype(int)
    return np.searchsorted(BAND_EDGES, wavelength), i, x - i


def _spread(wavelength, values):
    """Values at the measured wavelengths, put on the grid of each band [band, grid]."""
    band, i, x = _locate(wavelength)
    out = np.zeros((len(BAND_EDGES) + 1, len(GRID)))
    np.add.at(out, (band, i), values * (1.0 - x))
    np.add.at(out, (band, i + 1), values * x)
    return out


def _transform(spectra):
    return np.conj(np.fft.rfft(spectra, N))


def _sums(values, transforms):
    """Sum over the measurements of value x template for all redshifts at once, as a cross-correlation:
    [..., redshift step] for transforms [..., band, frequency]."""
    return np.fft.irfft(np.einsum('bk,...bk->...k', np.fft.rfft(values, N), transforms), N)[..., :len(Z)]


def _at(spectra, wavelength, step):
    """Spectra [..., band, grid] at observed wavelengths, moved to a redshift step."""
    band, i, x = _locate(wavelength)
    return (1.0 - x) * spectra[..., band, i - step] + x * spectra[..., band, i - step + 1]


class Fit:
    """Best fit of one class to a spectrum: chi2, step (redshift Z[step]) and what is derived from them."""

    cost = 0.0                                                          # what a more complicated model adds to chi2

    def __init__(self, spec):
        self.spec, self.w = spec, spec.error ** -2.0
        chi2 = self.search()                                            # [template, redshift step]
        self.scale = max(1.0, float(chi2.min()) / max(len(spec) - 4, 1))    # divides chi-square if no template fits
        p = np.exp(-0.5 * (chi2 - chi2.min()) / self.scale).sum(0)
        self.probability = p / p.sum()
        self.templates = np.argmin(chi2, 0)                             # the best one at each redshift
        self.step = int(np.argmax(p))
        self.chi2 = float(np.sum(self.w * (spec.flux - self.model(spec.wavelength)) ** 2)) + self.cost

    @property
    def best(self):
        return int(self.templates[self.step])

    @property
    def what(self):
        return f'a {self.kind} at z = {self.z:.2f}'

    def at(self, step):
        """The best fit at another redshift."""
        other = copy.copy(self)
        other.step = step
        return other

    @property
    def z(self):
        return float(Z[self.step])

    def interval(self, level=0.68):
        """Smallest redshift range that holds `level` of the probability in the peak around the best redshift. Taking
        the square root of the probability makes up for templates that are never exactly right (docs/method.md)."""
        p, lo, hi = self.probability ** 0.5, self.step, self.step
        while lo > 0 and 0 < p[lo - 1] <= p[lo]:
            lo -= 1
        while hi < len(p) - 1 and 0 < p[hi + 1] <= p[hi]:
            hi += 1
        order = lo + np.argsort(p[lo:hi + 1])[::-1]
        total = np.cumsum(p[order])
        keep = order[:np.searchsorted(total, level * total[-1]) + 1]
        return Z[keep.min()], Z[keep.max()]

    def misfit(self):
        """Reduced chi-square of the averages per channel, with a template error of 10%."""
        mean, model = self.spec.channels(), self.spec.channels(self.model(self.spec.wavelength))
        return float(np.mean((mean.flux - model) ** 2 / (mean.error ** 2 + (0.1 * model) ** 2)))

    def _amplitude(self, model):
        norm = np.sum(self.w * model ** 2)
        return max(np.sum(self.w * self.spec.flux * model), 0.0) / norm if norm > 0 else 0.0

    def _amplitudes(self, x, dust):
        """Least-squares amplitudes of a spectrum x and of the hot dust that comes with it."""
        def total(a, b):
            return np.sum(self.w * a * b)
        f = self.spec.flux
        r = _dust(total(f, x), total(f, dust), total(x, x), total(x, dust), total(dust, dust))
        a = self._amplitude(x + r * dust)
        return a, a * r


@functools.cache
def _quasar_transforms():
    t = quasars()
    k, l = np.triu_indices(5)
    return _transform(t), _transform(t[:, k] * t[:, l])


def _dust(fx, fd, xx, xd, dd):
    """Least-squares ratio of the hot dust d to the rest of the spectrum x, between 0 and MAX_DUST. The arguments are
    sums of flux x model and of model x model."""
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.nan_to_num((fd * xx - fx * xd) / (fx * dd - fd * xd), nan=0.0, posinf=MAX_DUST, neginf=0.0)
        return np.where(fx * dd - fd * xd > 0, ratio.clip(0.0, MAX_DUST), np.where(fd > 0, MAX_DUST, 0.0))


class QuasarFit(Fit):
    """Continuum, emission lines and hot dust, all reddened, and the host galaxy at low redshift."""

    name, kind = 'qso', 'quasar'

    def search(self):
        single, products = _quasar_transforms()
        f = np.moveaxis(_sums(_spread(self.spec.wavelength, self.w * self.spec.flux), single), 1, 0)
        k, l = np.triu_indices(5)
        m = np.empty((5,) + f.shape)
        m[k, l] = m[l, k] = np.moveaxis(_sums(_spread(self.spec.wavelength, self.w), products), 1, 0)
        mixes = np.array([(1.0, uv, optical, 0.0, host) for uv, optical, host in MIXES])
        chi2 = np.full((len(MIXES), len(QUASAR_EBV), len(Z)), np.inf)
        for host, end in ((False, len(Z)), (True, HOST_Z)):
            i, z = (mixes[:, 4] > 0.0) == host, slice(QUASAR_Z, end)
            c, fz, mz = mixes[i], f[..., z], m[..., z]
            fx, xd = np.tensordot(c, fz, 1), np.tensordot(c, mz[3], 1)                      # x: quasars without dust
            xx = np.tensordot(c[:, :, None] * c[:, None], mz, 2)
            r = _dust(fx, fz[3], xx, xd, mz[3, 3])
            with np.errstate(divide='ignore', invalid='ignore'):
                chi2[i, :, z] = -(fx + r * fz[3]).clip(0.0) ** 2 / (xx + 2.0 * r * xd + r ** 2 * mz[3, 3])
        chi2 = (chi2 + np.sum(self.w * self.spec.flux ** 2)).reshape(-1, len(Z))
        self.plain = np.argmin(chi2[:PLAIN], 0)                         # the best one without lines at each redshift
        return chi2[PLAIN:]

    def _parts(self, wavelength, template):
        """Quasar with its host galaxy, and hot dust, at the wavelengths."""
        uv, optical, host = MIXES[template // len(QUASAR_EBV)]
        t = _at(quasars()[template % len(QUASAR_EBV)], wavelength, self.step)
        return t[0] + host * t[4] + uv * t[1] + optical * t[2], t[3]

    def model(self, wavelength, template=None):
        template = PLAIN + self.best if template is None else template
        a, d = self._amplitudes(*self._parts(self.spec.wavelength, template))
        x, dust = self._parts(wavelength, template)
        return a * x + d * dust

    def evidence(self):
        """Chi-square that the emission lines save over the best quasar without lines at the same redshift. A single
        measurement could be a bad one and counts no more than ONE_POINT."""
        at, flux = self.spec.wavelength, self.spec.flux
        plain = self.model(at, self.plain[self.step])
        saved = self.w * ((flux - plain) ** 2 - (flux - self.model(at)) ** 2) / self.scale
        return float(np.minimum(saved, ONE_POINT).sum())


@functools.cache
def _galaxy_transforms():
    t, dust = galaxies()[1], in_bands(hot_dust())
    return [_transform(x) for x in (t, t ** 2, t * dust, dust, dust ** 2)]


class GalaxyFit(Fit):
    """Observed galaxies, and the same with the hot dust of an active nucleus."""

    name = kind = 'galaxy'

    def search(self):
        t, tt, td, d, dd = _galaxy_transforms()
        f, m = (_spread(self.spec.wavelength, v) for v in (self.w * self.spec.flux, self.w))
        fx, fd, xx, xd, dd = _sums(f, t), _sums(f, d), _sums(m, tt), _sums(m, td), _sums(m, dd)
        chi2 = np.full((2,) + fx.shape, np.inf)                         # without and with hot dust
        with np.errstate(divide='ignore', invalid='ignore'):
            z = slice(GALAXY_Z)
            chi2[0, :, z] = -fx[:, z].clip(0.0) ** 2 / xx[:, z].clip(1e-300)
            z = slice(ACTIVE_Z)
            fx, fd, xx, xd, dd = (x[..., z] for x in (fx, fd, xx, xd, dd))
            r = _dust(fx, fd, xx, xd, dd)
            chi2[1, :, z] = ACTIVE - (fx + r * fd).clip(0.0) ** 2 / (xx + 2.0 * r * xd + r ** 2 * dd).clip(1e-300)
        return np.sum(self.w * self.spec.flux ** 2) + chi2.reshape(-1, len(Z))

    @property
    def active(self):
        return self.best >= len(galaxies()[0])

    @property
    def cost(self):
        return ACTIVE if self.active else 0.0

    def _parts(self, wavelength):
        names, t = galaxies()
        x = _at(t[self.best % len(names)], wavelength, self.step)
        return x, _at(in_bands(hot_dust()), wavelength, self.step) if self.active else 0.0 * x

    def model(self, wavelength):
        a, d = self._amplitudes(*self._parts(self.spec.wavelength))
        x, dust = self._parts(wavelength)
        return a * x + d * dust


class StarFit(Fit):
    """Stars behind Galactic dust, at z = 0."""

    name, what = 'star', 'a star'

    def _stars(self, wavelength):
        _, i, x = _locate(wavelength)
        t = stars()[1]
        return (1.0 - x) * t[:, i] + x * t[:, i + 1]

    def search(self):
        t, f = self._stars(self.spec.wavelength), self.spec.flux
        chi2 = np.sum(self.w * f ** 2) - (t @ (self.w * f)).clip(0.0) ** 2 / (t ** 2 @ self.w)
        return chi2[:, None]

    def model(self, wavelength):
        return self._amplitude(self._stars(self.spec.wavelength)[self.best]) * self._stars(wavelength)[self.best]
