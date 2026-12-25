# How RedX works

RedX looks for quasars. It fits quasars, galaxies and stars to the single SPHEREx measurements of a source and compares
their χ². Galaxies and stars are there to be told apart from quasars. Where a quasar and another class fit almost
equally well, the emission lines decide.

## Measurements

RedX uses the single measurements at 0.75-5.05 µm that have a flux and a positive error ([input](guide.md#input)).
Errors are used as given. They must contain 3% of the flux, the repeatability of a single measurement
([SPHEREx Explanatory Supplement](https://irsa.ipac.caltech.edu/data/SPHEREx/docs/SPHEREx_Expsupp_QR.pdf)).

Isolated bad measurements are rejected and the fits repeated, until the same ones are rejected again. They are more
than 4σ and 20% away from the best fit of every class, and from what their four nearest neighbours do relative to it.
(σ is multiplied by the square root of the reduced χ², where that is above 1.)

## Templates

Every template is smoothed to the resolving power of the band that made each measurement: 39.5, 41.3, 40.7, 35.0,
111.5 and 127.7 for bands 1-6. The amplitude is free but not negative. Redshifts are spaced by 0.0009 (1+z).

**Quasars, 0.15 < z < 7.** One spectrum: the average quasar as SPHEREx sees it, with a continuum through 27 points and
20 emission lines ([the numbers](../redx/templates.py)). It was learned from the published SPHEREx spectra of 526 known
quasars at z = 0.15-6 (Davies et al. 2026 [a](https://arxiv.org/abs/2603.10135), [b](https://arxiv.org/abs/2604.13152);
[Stepney et al. 2026](https://doi.org/10.1051/0004-6361/202660798); [Li & Fynbo 2026](https://arxiv.org/abs/2610.13742);
[Cheng et al. 2026](https://arxiv.org/abs/2610.19838); [Flanagan 2026](https://doi.org/10.5281/zenodo.25250440);
Fig. 7 of [Kim et al. 2026](https://arxiv.org/abs/2607.10282)), most of them read off the figures of these papers.
RedX fitted each one at its published redshift, then the points and lines were adjusted to all of them at once by least
squares, and both steps were repeated until the fits got no better. The fit chooses

- the strength of the ultraviolet lines (Lyα to Mg II): 0, 1 or 2 times that in the template,
- the strength of the optical and infrared lines: 0.5, 1 or 2 times that in the template,
- the amount of hot dust: any value up to 8 times the continuum at 2 µm. The dust is a blackbody of 1244 K
  ([Temple et al. 2021](https://doi.org/10.1093/mnras/stab2586)) and one of 600 K, which gives 0.3 times as much light
  at 3 µm,
- the reddening E(B-V) of all this, with the extinction curve of the SMC
  ([Pei 1992](https://doi.org/10.1086/171637)): 13 values from -0.05 (bluer than the template) to 1.6,
- the light of the host galaxy, below z = 0.5: 0, 1 or 3 times the continuum at 1 µm, with the spectrum of the
  elliptical galaxy NGC 4552.

The lines are 5000 km/s wide. Their equivalent widths hold over a continuum with dust twice as bright at 2 µm, and are
390 Å for Hα and 79 Å for Paβ in the template. Transmission is 10% between 912 Å and Lyα, and 0 below.

**Galaxies, 0 < z < 3.** The atlas of [Brown et al. (2014)](https://doi.org/10.1088/0067-0049/212/2/18): 129 nearby
galaxies of all types, from the ultraviolet to the mid-infrared. Below z = 0.5, each of them may also contain the hot
dust of an active nucleus, the same as in the quasars, with up to 8 times the flux of the galaxy at 2 µm. RedX uses it
only if χ² falls by more than 10.

**Stars.** 50 spectra, each behind Galactic dust of E(B-V) = 0, 0.15, 0.4, 0.8 or 1.5
([Cardelli et al. 1989](https://doi.org/10.1086/167900)):

- 24 SPHEREx standards of type M8 to Y1 (SPIFF; [Gagné et al. 2026](https://arxiv.org/abs/2604.22012)),
- 3 SPHEREx averages of dwarfs of 2700-3000 K (SUDA; [Tu et al. 2026](https://doi.org/10.3847/1538-4357/ae9082)),
- 23 models of 3200-30000 K from the C3K library of FSPS
  ([Conroy et al. 2009](https://doi.org/10.1088/0004-637X/699/1/486);
  [Conroy & Gunn 2010](https://doi.org/10.1088/0004-637X/712/2/833)): dwarfs with [Fe/H] = 0 and -2, giants and hot
  stars.

## From the fit to the answer

χ² differences are divided by the reduced χ² of the best fit, where that is above 1. S/N is the median over the
102 spectral channels of SPHEREx. No template is exactly right, so the quality of a fit is judged by its misfit: the
reduced χ² of the channel averages, with 10% of the template added to their errors.

**Emission lines.** They count as much as they improve χ² over the best quasar without lines at the same redshift, with
any reddening, dust and host galaxy. In this sum, one measurement counts 9 at most, so that a single bad one cannot pass
for a line.

**Class.** The lowest χ² wins, except in two cases. The first one that applies decides, the result is not `secure`, and
the other class is in the note.

1. **Nearby galaxy or star?** Galaxies as near as z < 0.02 are hardly ever point sources, and many look like stars at
   this resolution. If a star's χ² is less than 1.35 times as large, the source is called a star.
2. **Quasar or not?** This is open if the χ² of a quasar is less than 10 higher than the lowest one, or if a galaxy with
   hot dust fits less than 1.5 times better than a quasar, which has hot dust, too. If its emission lines are confirmed,
   the source is called a quasar. If not, it keeps the class that fits best.

The emission lines are confirmed if they improve χ² by more than 9. Fainter ones are, too, if the best galaxy has hot
dust, which makes it an active nucleus, and the redshift of the quasar to within 0.05 (1+z). They must still improve χ²,
and other redshifts of the quasar must have a probability below 20% in all.

A result is `inconclusive` if

| Note | Rule |
|---|---|
| usable measurements in only … channels | fewer than 20 channels have data |
| too noisy | S/N below 1.3, unless the source is a quasar whose lines improve χ² by more than 9 |
| no template fits | misfit above 1.5 for a galaxy, or 5 for a star or quasar |
| maybe a quasar at …, but no clear emission lines | the lines are not confirmed, and something else speaks against a quasar: one of the first three rules below, or the lines make the fit worse |

Otherwise it is `probable` with the first note that applies, or `secure`:

| Note | Rule |
|---|---|
| a star, a galaxy at …, a quasar at … is also possible | its χ² is less than 10 higher |
| z = … is also possible | redshifts further away than 0.05 (1+z) have a probability above 5% in all |
| poor fit | misfit above 1.5, unless the lines of a quasar improve χ² by more than 30 |
| no clear emission lines | the lines improve χ² by less than 9 |
| weak emission lines | the lines of a quasar improve χ² by less than 15 |

## Redshift interval

The probability of a redshift is the sum of exp(-χ²/2) over all templates. The best redshift is its maximum. The
interval is the smallest one that holds 68% of the square root of this probability in the peak around the best
redshift, widened in quadrature by 0.002 (1+z) for quasars and 0.008 (1+z) for galaxies. The square root and the
widening make up for templates that are never exactly right.
