# Changes

## 1.0.0

First public release. RedX is now made to find quasars, and galaxies and stars are there to be told apart from them.
Compared with the development version 0.1.0.dev0:

**Simpler to use**

- One input: a `.tbl` or `.fits` table of one source with the columns `wavelength` [µm], `flux` and `error` [µJy].
  Other formats, SPIFF run folders and the flags of IRSA and SPIFF are no longer read, so bad measurements must be
  left out beforehand.
- One output: `redx FILE ...` prints a table of `file`, `class`, `z`, `z_lo`, `z_hi`, `quality` and `note`, and
  `redx.classify(file)` returns the same as a dict. One `note` in plain words replaces `reason`, `warnings` and the
  quality `low`, and `z_RedX` is now `z`. All options and the figures are gone.
- One set of templates for everyone, all in the package: nothing is downloaded. The optional BT-Settl and IRTF
  libraries, their import commands and the distance limits are gone.

**Fits**

- Quasars: the template is learned from 526 real SPHEREx quasars. The strength of the emission lines, the hot dust and the
  reddening are free, and below z = 0.5 the light of the host galaxy is included.
- Galaxies: the 129 observed galaxies of Brown et al. (2014) instead of 4 model spectra. Nearby ones can have the hot
  dust of an active nucleus.
- Stars: 50 spectra from 30000 K to type Y1.
- Every single measurement is fitted, at the spectral resolution of its band.
- Emission lines that improve the fit decide between a quasar and another class that fits about as well. One measurement
  alone cannot pass for a line. Without clear lines, a quasar is accepted only if nothing else fits, or if an active
  galaxy fits at the same redshift.
- Redshift intervals for galaxies too.

**Fixed**

- Isolated bad measurements are rejected.
- Blank cells are missing values, not zero flux.
- Errors are used as given: no 3% is added any more. They must contain the repeatability of a single measurement.
