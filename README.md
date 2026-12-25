<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/redx_logo_dark.svg">
    <img src="docs/logo/redx_logo.svg" alt="RedX" width="360">
  </picture>
</p>

RedX finds quasars in [SPHEREx](https://irsa.ipac.caltech.edu/Missions/spherex.html) spectra and measures their
redshifts. It also recognises galaxies and stars, so that they are not taken for quasars.

## Install

```bash
pip install git+https://github.com/RomeoPallikkara/redx
```

## Use

RedX reads one spectrum per file: a `.tbl` or `.fits` table with the columns `wavelength` [µm], `flux` and `error`
[µJy], one row per measurement ([details](docs/guide.md#input)). With our [example.tbl](docs/example.tbl):

```bash
redx example.tbl
```

```
file,class,z,z_lo,z_hi,quality,note
example.tbl,qso,2.5027,2.4950,2.5104,secure,
```

`redx *.fits > results.csv` saves the table for many spectra. In Python, `redx.classify('example.tbl')` returns the
same columns as a dict.

## More

- [Guide](docs/guide.md): the input, what the results mean, and which quasars to trust
- [How RedX works](docs/method.md): the templates, the fit and the rules
- Questions and wrong results: please [open an issue](https://github.com/RomeoPallikkara/redx/issues)
- If you use RedX, please [cite it](CITATION.cff). Licence: [MIT](LICENSE), and
  [their own](redx/data/README.md) for the bundled spectra
