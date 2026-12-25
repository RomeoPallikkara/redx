"""Reads a SPHEREx spectrum: a .tbl (IPAC) or .fits table of one source, with the columns wavelength [um], flux and
error [uJy], one row per measurement."""
import os
import warnings

import numpy as np
from astropy import units as u
from astropy.table import Table

FORMATS = {'.tbl': 'ipac', '.fits': 'fits'}
UNITS = {'wavelength': u.um, 'flux': u.uJy, 'error': u.uJy}
# The 102 spectral channels of SPHEREx: 17 in each band [um]
CHANNELS = np.concatenate([np.geomspace(a, b, 18)[:17] for a, b in (
    (0.745, 1.10), (1.10, 1.64), (1.64, 2.42), (2.42, 3.82), (3.82, 4.42), (4.42, 5.06))] + [[5.06]])


class Spectrum:
    """Measurements of one source: wavelength [um], flux density f_nu and its error [uJy].

    Rows without a finite flux and a positive error, or outside 0.75-5.05 um, are dropped."""

    def __init__(self, wavelength, flux, error):
        w, f, e = (np.ma.filled(np.ma.asarray(x, float), np.nan) for x in (wavelength, flux, error))
        if w.ndim != 1 or not w.shape == f.shape == e.shape:
            raise ValueError('wavelength, flux and error must have the same length')
        ok = np.isfinite(w) & np.isfinite(f) & np.isfinite(e) & (e > 0)
        if ok.any() and not 0.5 < np.median(w[ok]) < 6.0:
            raise ValueError('wavelengths must be in micrometres (SPHEREx covers 0.75 to 5)')
        ok &= (w > 0.75) & (w < 5.05)
        order = np.argsort(w[ok], kind='stable')
        self.wavelength, self.flux, self.error = w[ok][order], f[ok][order], e[ok][order]

    def __len__(self):
        return len(self.wavelength)

    def select(self, keep):
        return Spectrum(self.wavelength[keep], self.flux[keep], self.error[keep])

    def channels(self, values=None):
        """Inverse-variance means in the 102 channels of SPHEREx, as a Spectrum; or the same means of `values`."""
        i = np.searchsorted(CHANNELS, self.wavelength, side='right') - 1
        w = self.error ** -2.0
        total = np.bincount(i, w, 102)
        full = total > 0

        def mean(v):
            return np.bincount(i, w * v, 102)[full] / total[full]
        if values is not None:
            return mean(values)
        return Spectrum(mean(self.wavelength), mean(self.flux), total[full] ** -0.5)


def read(path):
    """Spectrum from a .tbl or .fits file."""
    path = os.fspath(path)
    form = FORMATS.get(os.path.splitext(path)[1].lower())
    if form is None:
        raise ValueError('RedX reads .tbl and .fits files')
    if not os.path.isfile(path):
        raise FileNotFoundError(f'no such file: {path}')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        table = Table.read(path, format=form)
    columns = []
    for name, unit in UNITS.items():
        found = [c for c in table.colnames if c.lower() == name]
        if len(found) != 1:
            what = f'{len(found)} {name} columns' if found else f'no {name} column'
            raise ValueError(f'{what} (RedX needs wavelength [um], flux and error [uJy])')
        column = table[found[0]]
        if column.unit is not None and column.unit != unit:
            raise ValueError(f'{name} must be in {unit}, not {column.unit}')
        columns.append(column)
    return Spectrum(*columns)
