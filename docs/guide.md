# Guide to RedX

- [Input](#input)
- [Use](#use)
- [What the results mean](#what-the-results-mean)
- [Which quasars to trust](#which-quasars-to-trust)
- [Where RedX can go wrong](#where-redx-can-go-wrong)
- [Contributing](#contributing)

[How RedX works](method.md) describes the templates, the fit and every rule.

## Input

One file per source: a `.tbl` (IPAC) or `.fits` table with the columns

| Column | Unit |
|---|---|
| `wavelength` | µm |
| `flux` | µJy (f<sub>ν</sub>) |
| `error` | µJy |

and one row per single measurement. Other columns are ignored. If the table states units, they must be these.

- Leave out the measurements that are flagged as bad.
- The errors must include the 3% repeatability of a single SPHEREx measurement. Those of IRSA already do.
- Rows outside 0.75-5.05 µm, or without a flux or a positive error, are not used.

## Use

```bash
redx spectrum.fits               # prints the result
redx *.fits > results.csv        # many spectra, saved as a table
```

```python
import redx

redx.classify('spectrum.fits')   # the same columns, as a dict
```

A spectrum takes about a second. RedX needs Python 3.10 or later and works without internet.

## What the results mean

| Column | Meaning |
|---|---|
| `file` | the spectrum |
| `class` | `qso` (a quasar), `galaxy` or `star`; `inconclusive` when no answer is safe; `error` when the file cannot be read |
| `z`, `z_lo`, `z_hi` | redshift and its 68% interval, for quasars and galaxies |
| `quality` | `secure`, or `probable` if something speaks against the result |
| `note` | what speaks against it, why it is inconclusive, or why the file cannot be read |

| Note | Meaning |
|---|---|
| a star is also possible, a galaxy at z = 0.52 is also possible, z = 2.31 is also possible | this alternative fits almost as well |
| weak emission lines | the lines of the quasar are only just detected |
| no clear emission lines | it fits a quasar and nothing else, but its lines are lost in the noise |
| poor fit | the best template is off by more than the errors allow |
| maybe a quasar at z = 5.62, but no clear emission lines | `inconclusive`: a quasar fits best, but nothing confirms it |
| too noisy | `inconclusive` |
| no template fits | `inconclusive`: an unusual source, light from a neighbour, or bad data |
| usable measurements in only 7 of the 102 channels | `inconclusive`: RedX needs 20 |

## Which quasars to trust

| You want | Take |
|---|---|
| only sure quasars | `class` is `qso` and `quality` is `secure` |
| a good sample | `class` is `qso` |
| as many quasars as possible | also every row with "quasar" in the `note` |

## Where RedX can go wrong

- **Quasars below z = 1.** SPHEREx sees few of their lines, and the light of the host galaxy dilutes them.
- **Quasars below z = 0.15.** RedX does not look for them, because their Hα line is out of range. They come out as
  galaxies, as quasars at z = 0.15, or as `inconclusive`.
- **Neighbours.** Light from a neighbour, such as a star, can make the result wrong. Look at an image of the field.
- **Quasars above z = 4**, where few lines are left. Some come out as galaxies, or as quasars at a lower redshift.
- **Blazars**, whose jet outshines the emission lines. They can get a wrong redshift.
- **Unusual stars**, such as white dwarfs with an infrared excess, can come out as galaxies.

## Contributing

Found a wrong result, or a file that RedX cannot read? Please
[open an issue](https://github.com/RomeoPallikkara/redx/issues) and attach the file. Code is welcome as a pull
request.
