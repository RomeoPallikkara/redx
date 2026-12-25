# Templates bundled with RedX

`templates.npz` holds the spectra of 129 galaxies and 50 stars (f_ν, normalised to a maximum of 1), on the wavelength
grid of `redx/templates.py`, made from these sources. Please cite their authors.

| Templates | Source | Licence |
|---|---|---|
| 129 galaxies | Atlas of galaxy spectra, Brown et al. 2014, ApJS 212, 18; [Monash University](https://store.erc.monash.edu/experiment/view/104) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| 23 stars, 3200-30000 K | C3K models from [FSPS](https://github.com/cconroy20/fsps), smoothed to the resolution of SPHEREx | [MIT](#licence-of-fsps) |
| 3 dwarfs, 2700-3000 K | SPHEREx Ultracool Dwarf Spectrophotometric Atlas (SUDA), Tu et al. 2026, ApJ 1008, 250; [doi:10.5281/zenodo.20659257](https://doi.org/10.5281/zenodo.20659257), v1, `atlas/spectra/` | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| 24 dwarfs, M8 to Y1 | SPIFF spectral standards, Gagné et al. 2026, [arXiv:2604.22012](https://arxiv.org/abs/2604.22012); [doi:10.5281/zenodo.19051216](https://doi.org/10.5281/zenodo.19051216), version QR2-2026-04-24, `spiff_templates_hybrid_csv.zip`. Below 1.007 µm, where they start, each is continued with the SUDA spectrum of the same temperature, scaled to it over 1.0-1.15 µm (median ratio) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

The quasar template is not here. It is a few numbers in `redx/templates.py`, learned from SPHEREx spectra
([How RedX works](../../docs/method.md#templates)).

## Licence of FSPS

MIT License. Copyright (c) 2009-2021 Charlie Conroy & contributors.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
