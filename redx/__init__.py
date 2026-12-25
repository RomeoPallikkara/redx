"""RedX finds quasars in SPHEREx spectra and measures their redshifts. It also recognises galaxies and stars.

    import redx
    redx.classify('spectrum.fits')
"""
__version__ = '1.0.0'

from .core import classify

__all__ = ['classify', '__version__']
