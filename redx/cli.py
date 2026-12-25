"""The redx command: prints the class and redshift of each spectrum as a CSV table."""
import argparse
import csv
import glob
import os
import sys

import numpy as np

from . import __version__
from .core import COLUMNS, classify


def _cell(value):
    if isinstance(value, float):
        return f'{value:.4f}' if np.isfinite(value) else ''
    return value


def main(argv=None):
    p = argparse.ArgumentParser(prog='redx', description='Finds quasars in SPHEREx spectra and measures their '
                                'redshifts. Prints a CSV table; redx *.fits > results.csv saves it.')
    p.add_argument('file', nargs='+', help='spectrum: a .tbl or .fits table with the columns wavelength [um], flux '
                   'and error [uJy]. Patterns such as *.fits are expanded')
    p.add_argument('--version', action='version', version=f'redx {__version__}')
    files = [g for f in p.parse_args(argv).file for g in ([f] if os.path.exists(f) else sorted(glob.glob(f)) or [f])]
    table = csv.writer(sys.stdout, lineterminator='\n')
    table.writerow(('file', *COLUMNS))
    errors = 0
    for f in files:
        try:
            r = classify(f)
        except Exception as e:                      # an unreadable file must not stop the others
            errors += 1
            r = {'class': 'error', 'note': ' '.join(str(e).split()) or type(e).__name__}
        table.writerow((f, *(_cell(r.get(c, '')) for c in COLUMNS)))
        sys.stdout.flush()
    return 1 if errors else 0
