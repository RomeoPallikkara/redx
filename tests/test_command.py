"""The redx command and the documentation."""
import csv
import io
import re
from pathlib import Path

from astropy import units as u
from astropy.table import Table
from simulate import simulate

import redx
from redx import core, fit, templates
from redx.cli import main

ROOT = Path(__file__).parent.parent


def write(path, name, z=0.0, **kw):
    w, f, e = simulate(name, z, **kw)
    form = 'ipac' if path.suffix == '.tbl' else 'fits'
    Table({'wavelength': w * u.um, 'flux': f * u.uJy, 'error': e * u.uJy}).write(path, format=form)


def run(args, capsys):
    """Exit status and the printed table, by file."""
    status = main(args)
    return status, {r['file']: r for r in csv.DictReader(io.StringIO(capsys.readouterr().out))}


def test_command(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    write(tmp_path / 'a.tbl', 'quasar', 2.5)
    write(tmp_path / 'b.fits', 'NGC 3310', 0.8)
    write(tmp_path / 'c.fits', 'T5')
    (tmp_path / 'd.fits').write_text('not fits')
    status, r = run(['a.tbl', 'b.fits', 'missing.tbl', 'c.fits', 'd.fits', 'e.csv'], capsys)
    assert status == 1 and list(r) == ['a.tbl', 'b.fits', 'missing.tbl', 'c.fits', 'd.fits', 'e.csv']
    assert list(r['a.tbl']) == ['file', *core.COLUMNS]
    assert (r['a.tbl']['class'], r['a.tbl']['quality']) == ('qso', 'secure') and abs(float(r['a.tbl']['z']) - 2.5) < 0.03
    assert r['b.fits']['class'] == 'galaxy' and (r['c.fits']['class'], r['c.fits']['z']) == ('star', '')
    assert all(r[f]['class'] == 'error' and r[f]['note'] for f in ('missing.tbl', 'd.fits', 'e.csv'))
    assert 'nan' not in str(r) and r['e.csv']['note'] == 'RedX reads .tbl and .fits files'
    assert run(['a.tbl'], capsys) == (0, {'a.tbl': r['a.tbl']})
    assert run(['*.fits', '*.tbl'], capsys)[1].keys() == {'b.fits', 'c.fits', 'd.fits', 'a.tbl'}    # as on Windows


# --- documentation --------------------------------------------------------------------------------------------------

def page(name):
    return (ROOT / name).read_text(encoding='utf-8')


def test_guide_describes_every_column():
    text = page('docs/guide.md')
    for name in (*core.COLUMNS, 'file', 'secure', 'probable', 'error', 'redx.classify'):
        assert f'`{name}`' in text or name in text, name


def test_guide_explains_every_note():
    """Each note in core.py, without its numbers, is in the guide."""
    text = page('docs/guide.md')
    lines = re.findall(r"note(?:'\])? = (.+)", page('redx/core.py'))
    notes = [note for line in lines for note in re.findall(r"'([^']+)'", line)]
    assert len(notes) >= 9 and 'no clear emission lines' in notes
    for note in notes:
        for part in re.split(r'\{[^}]*\}', note):
            assert part.strip() in text, note


def test_method_page_states_the_rules_in_use():
    text, c = ' '.join(page('docs/method.md').split()), core
    for part in (f'fewer than {c.MIN_CHANNELS} channels', f'S/N below {c.LOW_SNR}',
                 f'more than {c.OUTLIER[0]:g}σ and {c.OUTLIER[1]:.0%} away',
                 f'no clear emission lines | the lines improve χ² by less than {c.EVIDENCE[0]:g} |',
                 f'the lines of a quasar improve χ² by less than {c.EVIDENCE[1]:g} |',
                 f'one measurement counts {fit.ONE_POINT:g} at most',
                 f'its χ² is less than {c.MARGIN:g} higher',
                 f'near as z < {c.NEARBY[0]}', f'less than {c.NEARBY[1]} times as large',
                 f'fits less than {c.RIVAL} times better than a quasar',
                 f'confirmed if they improve χ² by more than {c.EVIDENCE[0]:g}.',
                 f'the redshift of the quasar to within {c.SAME_Z:g} (1+z)',
                 f'must have a probability below {c.CLEAR_Z:.0%} in all',
                 f'misfit above {c.POOR_FIT}, unless the lines of a quasar improve χ² by more than {c.EVIDENCE[2]:g} |', f"misfit above {c.NO_FIT['galaxy']} for a galaxy, or {c.NO_FIT['star']:g} for a star or quasar",
                 f'χ² falls by more than {fit.ACTIVE:g}',
                 f"below z = 0.5: {', '.join(f'{h:g}' for h in fit.HOSTS[:-1])} or {fit.HOSTS[-1]:g} times the continuum",
                 f'elliptical galaxy {templates.HOST}', f'through {len(templates.CONTINUUM)} points',
                 f'{len(templates.LINES + templates.FAINT_LINES)} emission lines', f'{templates.LINE_WIDTH:g} km/s wide',
                 f"{dict(line[::2] for line in templates.LINES)['Hα']:g} Å for Hα", f"{dict(line[::2] for line in templates.LINES)['Paβ']:g} Å for Paβ",
                 'ultraviolet lines (Lyα to Mg II): {:g}, {:g} or {:g} times that in the template'.format(*fit.UV_LINES),
                 'infrared lines: {:g}, {:g} or {:g} times that in the template'.format(*fit.OPTICAL_LINES),
                 f'a blackbody of {templates.DUST[0][0]:.0f} K',
                 f'one of {templates.DUST[1][0]:g} K, which gives {templates.DUST[1][1]} times as much light at 3 µm',
                 f'have a probability above {c.OTHER_Z:.0%}', f"by {c.SIGMA_Z['qso']} (1+z) for quasars",
                 f"{c.SIGMA_Z['galaxy']} (1+z) for galaxies"):
        assert part in text, part


def test_links_between_the_pages():
    for name in ('README.md', 'docs/guide.md', 'docs/method.md', 'redx/data/README.md'):
        for link in re.findall(r'\]\(([^)]+)\)', page(name)):
            if '://' not in link:
                path, _, part = link.partition('#')
                target = (ROOT / name).parent / path if path else ROOT / name
                assert target.exists(), (name, link)
                titles = [re.sub(r'[^\w -]', '', t.lower()).replace(' ', '-') for t in re.findall(r'^#+ (.+)$', page(target), re.M)] if part else [part]
                assert part in titles, (name, link)


def test_version_is_the_same_everywhere():
    assert f'version: {redx.__version__}\n' in page('CITATION.cff')
    assert re.search(r'^## (\S+)', page('CHANGELOG.md'), re.MULTILINE)[1] == redx.__version__


def test_example_in_the_readme(monkeypatch, capsys):
    monkeypatch.chdir(ROOT / 'docs')
    assert main(['example.tbl']) == 0
    assert capsys.readouterr().out in page('README.md')
