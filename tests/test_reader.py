"""Input: .tbl and .fits tables with the columns wavelength [um], flux and error [uJy]."""
import numpy as np
import pytest
from astropy import units as u
from astropy.table import MaskedColumn, Table
from simulate import simulate

from redx.reader import CHANNELS, Spectrum, read

W, F, E = simulate('quasar', 2.5)
N = len(W)


def same(spec, keep=slice(None)):
    return all(np.allclose(a, b[keep], rtol=1e-6) for a, b in ((spec.wavelength, W), (spec.flux, F), (spec.error, E)))


@pytest.mark.parametrize('file,form', [('a.tbl', 'ipac'), ('a.fits', 'fits'), ('A.FITS', 'fits')])
def test_formats(tmp_path, file, form):
    Table({'wavelength': W * u.um, 'flux': F * u.uJy, 'error': E * u.uJy}).write(tmp_path / file, format=form)
    assert same(read(tmp_path / file))
    Table({'WAVELENGTH': W, 'Flux': F, 'error': E, 'other': np.ones(N)}).write(tmp_path / ('b' + file), format=form)
    assert same(read(str(tmp_path / ('b' + file))))                     # units are optional, and case does not matter


@pytest.mark.parametrize('file,form', [('a.tbl', 'ipac'), ('a.fits', 'fits')])
def test_blank_cells_are_missing_not_zero(tmp_path, file, form):
    Table({'wavelength': W, 'flux': MaskedColumn(F, mask=np.arange(N) < 10), 'error': E}).write(tmp_path / file, format=form)
    assert same(read(tmp_path / file), slice(10, None))


def test_clear_errors(tmp_path):
    good = {'wavelength': W * u.um, 'flux': F * u.uJy, 'error': E * u.uJy}
    cases = (({**good, 'wavelength': W * 1e4 * u.AA}, 'wavelength must be in um, not Angstrom'),
             ({**good, 'error': E * 1e-3 * u.mJy}, 'error must be in uJy'),
             ({'wavelength': W, 'flux': F, 'flux_err': E}, 'no error column'),
             ({**good, 'FLUX': 1e3 * F}, '2 flux columns'),
             ({'wavelength': W * 1e4, 'flux': F, 'error': E}, 'micrometres'))
    for i, (columns, message) in enumerate(cases):
        Table(columns).write(tmp_path / f'{i}.fits')
        with pytest.raises(ValueError, match=message):
            read(tmp_path / f'{i}.fits')
    for name in ('a.csv', 'a.fits.gz', 'a'):
        with pytest.raises(ValueError, match='RedX reads .tbl and .fits files'):
            read(tmp_path / name)
    for name in ('missing.tbl', 'missing.fits'):
        with pytest.raises(FileNotFoundError, match='no such file'):
            read(tmp_path / name)
    with pytest.raises(ValueError, match='same length'):
        Spectrum(W, F, E[:-1])


def test_spectrum_drops_unusable_rows_and_sorts():
    w, f, e = W[::-1].copy(), F[::-1].copy(), E[::-1].copy()
    f[0], e[1], e[2], w[3], w[4] = np.nan, 0.0, -1.0, 0.70, 5.10
    assert same(Spectrum(w, f, e), slice(0, N - 5))
    assert same(Spectrum(w[5:], np.ma.masked_array(f[5:], np.arange(N - 5) == 0), e[5:]), slice(0, N - 6))


def test_channels():
    spec = Spectrum(W, F, E)
    c = spec.channels()
    assert 80 <= len(c) <= 102 and np.isclose(np.sum(c.error ** -2), np.sum(E ** -2))
    assert np.isclose(np.sum(c.flux / c.error ** 2), np.sum(F / E ** 2))
    assert np.allclose(spec.channels(np.ones(N)), 1.0)
    edges = np.searchsorted(CHANNELS, (0.75, 1.10, 1.64, 2.42, 3.82, 4.42, 5.05), side='right') - 1
    assert list(edges) == [0, 17, 34, 51, 68, 85, 101]                   # 17 channels per band
