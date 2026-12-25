"""Class and redshift of one SPHEREx spectrum."""
import numpy as np

from .fit import GalaxyFit, QuasarFit, StarFit
from .reader import read
from .templates import Z

COLUMNS = ('class', 'z', 'z_lo', 'z_hi', 'quality', 'note')

MIN_CHANNELS = 20
LOW_SNR = 1.3                 # median S/N per channel below which only quasars with clear lines are accepted
OUTLIER = (4.0, 0.2)          # an isolated measurement is rejected if it is off by more than 4 sigma and 20%
EVIDENCE = (9.0, 15.0, 30.0)  # chi-square that a quasar's lines must save to be clear, secure, and secure in a poor fit
MARGIN = 10.0                 # chi-square difference below which another class is possible, too
NEARBY = (0.02, 1.35)         # a galaxy below z = 0.02 must fit 1.35 times better than a star: few are point sources
RIVAL = 1.5                   # and one with hot dust 1.5 times better than a quasar, or the emission lines decide
POOR_FIT = 1.5                # reduced chi-square, with a template error of 10%, above which a result is not secure
NO_FIT = {'galaxy': 1.5, 'star': 5.0, 'qso': 5.0}       # and above which no template fits: galaxies need a good fit
OTHER_Z = 0.05                # probability of other redshifts above which a result is not secure
CLEAR_Z = 0.2                 # and below which a galaxy with hot dust can confirm the redshift of a quasar
SAME_Z = 0.05                 # redshifts closer than this times 1+z are the same
SIGMA_Z = {'qso': 0.002, 'galaxy': 0.008}     # systematic error of z / (1+z)


class Result(dict):
    """The columns of one result, with the measurements used, the best fit and the alternative."""

    def __init__(self, spectrum):
        super().__init__({c: np.nan if c.startswith('z') else '' for c in COLUMNS})
        self['class'] = 'inconclusive'
        self.used, self.fit, self.other = spectrum, None, None


def classify(path):
    """Class and redshift of the spectrum in a .tbl or .fits file (docs/guide.md). Returns a dict with the columns
    class, z, z_lo, z_hi, quality and note."""
    return dict(classify_spectrum(read(path)))


def classify_spectrum(spec):
    """classify() of a reader.Spectrum, as a Result."""
    result = Result(spec)
    channels = len(spec.channels())
    if channels < MIN_CHANNELS:
        result['note'] = f'usable measurements in only {channels} of the 102 channels'
        return result
    spec, fits = _fit(spec)
    quasar, galaxy, star = fits
    best, second = sorted(fits, key=lambda f: f.chi2)[:2]
    margin = (second.chi2 - best.chi2) / best.scale
    evidence = quasar.evidence()
    lines = evidence > EVIDENCE[0]
    # faint lines are enough if a galaxy with hot dust, which is an active nucleus, too, confirms the redshift
    found = lines or (evidence > 0.0 and galaxy.active and _same(galaxy.z, quasar.z)
                      and _others(quasar).sum() < CLEAR_Z)
    if best is galaxy and best.z < NEARBY[0] and star.chi2 < NEARBY[1] * best.chi2:
        best, second, margin = star, best, 0.0
    elif best is not quasar and (quasar.chi2 < best.chi2 + MARGIN * best.scale
                                 or best is galaxy and best.active and quasar.chi2 < RIVAL * best.chi2):
        best, second, margin = (quasar, best, 0.0) if found else (best, quasar, 0.0)
    mean = spec.channels()
    snr = float(np.median(mean.flux / mean.error))
    result.used = spec
    if snr < LOW_SNR and not (best is quasar and lines):
        result['note'] = 'too noisy'
        return result
    result.fit = best
    misfit = best.misfit()
    if misfit > NO_FIT[best.name]:
        result['note'] = 'no template fits'
        return result
    other = second if margin < MARGIN else _other_redshift(best)
    if other:
        same = other.name == best.name
        note = f'z = {other.z:.2f} is also possible' if same else f'{other.what} is also possible'
    elif misfit > POOR_FIT and not (best is quasar and evidence > EVIDENCE[2]):
        note = 'poor fit'
    elif best is quasar and evidence < EVIDENCE[1]:
        note = 'weak emission lines' if lines else 'no clear emission lines'
    else:
        note = ''
    if best is quasar and not found and (evidence < 0.0 or note != 'no clear emission lines'):
        result['note'] = f'maybe a quasar at z = {best.z:.2f}, but no clear emission lines'
        return result
    result.other = other
    result.update({'class': best.name, 'quality': 'probable' if note else 'secure', 'note': note})
    if best.name != 'star':
        z, sigma = best.z, SIGMA_Z[best.name] * (1.0 + best.z)
        lo, hi = best.interval()
        result.update(z=z, z_lo=float(max(z - np.hypot(z - lo, sigma), 0.0)), z_hi=float(z + np.hypot(hi - z, sigma)))
    return result


def _same(z1, z2):
    return np.abs(z1 - z2) < SAME_Z * (1.0 + z2)


def _fit(spec):
    """The best fit of each class, without isolated bad measurements: they are rejected and the fits repeated, until
    the same ones are rejected again. Returns the measurements used and the fits."""
    bad = np.zeros(len(spec), bool)
    for _ in range(4):
        used = spec.select(~bad)
        fits = [QuasarFit(used), GalaxyFit(used), StarFit(used)]
        before, bad = bad, _outliers(spec, fits)
        if np.array_equal(before, bad):
            break
    return used, fits


def _outliers(spec, fits):
    """Isolated bad measurements: far from the best fit of every class, and from what their neighbours do."""
    bad = np.ones(len(spec), bool)
    error = OUTLIER[0] * spec.error * min(fit.scale for fit in fits) ** 0.5
    for fit in fits:
        model = fit.model(spec.wavelength)
        off = spec.flux - model
        near = np.median([np.roll(off, s) for s in (-2, -1, 1, 2)], axis=0)
        limit = np.maximum(error, OUTLIER[1] * np.abs(model))
        bad &= (np.abs(off) > limit) & (np.abs(off - near) > limit)
    return bad


def _others(fit):
    """The probability of each redshift, without the best one and those that are the same."""
    return np.where(_same(Z[:len(fit.probability)], fit.z), 0.0, fit.probability)


def _other_redshift(fit):
    """The fit at the best other redshift, if other redshifts have a probability above OTHER_Z."""
    p = _others(fit)
    return fit.at(int(np.argmax(p))) if p.sum() > OTHER_Z else None
