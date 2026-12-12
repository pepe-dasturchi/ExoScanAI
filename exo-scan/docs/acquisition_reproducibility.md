# Reproducing the NASA Data Download Process

EXO-SCAN guarantees deterministic, non-destructive acquisition from official NASA archives without downloading multi-gigabyte bulk tarballs.

## Step 1: Search & Resolve Target Identifier

Query NASA Exoplanet Archive TAP (`keplernames` + `pscomppars`) and MAST (`Mast.Name.Lookup`):

```bash
cd exo-scan/backend
PYTHONPATH=. python3 -m app.cli search "Kepler-10"
```

## Step 2: List Available Light Curve Files (Without Downloading)

Inspect available single-quarter FITS files (`_llc.fits` or `_slc.fits`) and file sizes:

```bash
PYTHONPATH=. python3 -m app.cli list "Kepler-10" --mission Kepler --cadence long
```

*Note*: EXO-SCAN automatically skips Data Validation Time Series (`_dvt.fits`), full reports (`_dvr.pdf`), Target Pixel Files (`_tpf.fits`), and `.tar` bundles.

## Step 3: Download Selected Observations & Provenance

Download up to `N` single-quarter FITS files into `exo-scan/data/raw/kepler/<target>/`:

```bash
PYTHONPATH=. python3 -m app.cli download "Kepler-10" --max-files 1
```

Re-running the exact command hits the SHA-256 verified local cache (`data/raw/cache_index.json`) and performs zero network downloads unless `--refresh` is passed.

## Step 4: Inspect Cached Light Curve

```bash
PYTHONPATH=. python3 -m app.cli inspect ../data/raw/kepler/kic_11904151/<filename>.fits
```
