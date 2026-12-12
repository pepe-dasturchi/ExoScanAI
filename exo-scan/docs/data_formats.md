# Astronomical Data Formats in EXO-SCAN

## 1. NASA Kepler Light Curve FITS (`*_llc.fits`, `*_slc.fits`)

Kepler light curves follow the **FITS (Flexible Image Transport System)** binary table standard (`.fits`, big-endian IEEE-754):

- **Primary HDU (`HDU 0`)**: Metadata-only header (`NAXIS = 0`) containing mission and target keywords:
  - `OBJECT`: Target designation (`kplr011904151`)
  - `KEPLERID`: Kepler Input Catalog (KIC) integer ID
  - `QUARTER`: Observing quarter (`0`–`17`)
  - `TELESCOP` / `INSTRUME`: `Kepler`
  - `RA_OBJ`, `DEC_OBJ`: J2000 equatorial coordinates (degrees)
  - `ORIGIN`: `NASA/Ames`
- **Extension HDU 1 (`EXTNAME = 'LIGHTCURVE'`, `XTENSION = 'BINTABLE'`)**:
  - `TIME` (`D`, 64-bit float): Barycentric Kepler Julian Date (`BKJD = BJD - 2454833.0`, stored via `BJDREFI` + `BJDREFF`).
  - `PDCSAP_FLUX` (`E`, 32-bit float): Systematic-corrected flux in `e-/s`. May contain `NaN` for thruster firings or data gaps.
  - `PDCSAP_FLUX_ERR` (`E`, 32-bit float): 1-sigma flux uncertainty in `e-/s`.
  - `SAP_FLUX` (`E`, 32-bit float): Uncorrected simple aperture photometry flux in `e-/s`.
  - `QUALITY` (`J`, 32-bit int): Bitmask quality flag (`0` = nominal cadence).
- **Cadence types**:
  - Long Cadence (`_llc.fits`): ~29.4 minutes (`1800 s`), typically ~75–500 KB per quarter.
  - Short Cadence (`_slc.fits`): ~58.8 seconds (`60 s`), typically ~5–15 MB per month.

## 2. TESS Light Curve FITS (`*_lc.fits`, Future Extension)

- Same FITS `LIGHTCURVE` BINTABLE schema with `SECTOR` instead of `QUARTER`, `TICID` instead of `KEPLERID`, and `BTJD = BJD - 2457000.0` (`BJDREFI = 2457000`).

## 3. Provenance Sidecar (`*.provenance.json`)

Every downloaded FITS file is paired with `<filename>.provenance.json` containing target identifiers, mission, `obsid`/`obs_id`, MJD & UTC time coverage, valid/missing cadence counts, SHA-256 digest, source MAST URI, and NASA attribution metadata.
