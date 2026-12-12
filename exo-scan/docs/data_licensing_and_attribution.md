# Data Licensing and Source Attribution Requirements

All astronomical datasets acquired by EXO-SCAN originate from official public NASA archives.

## 1. NASA Open Data & Public Domain Policy

Data products produced by NASA missions (Kepler, K2, TESS) and hosted by the **Mikulski Archive for Space Telescopes (MAST)** and the **NASA Exoplanet Archive** are generally in the public domain under **17 U.S.C. § 105** (U.S. Government works) and NASA's Science Mission Directorate (SMD) Open Data Policy, unless otherwise noted by a contributing community High-Level Science Product (HLSP).

## 2. Mandatory Scientific Acknowledgments & Citations

Any publication, dashboard, or derived ML dataset built with EXO-SCAN must include the following standard acknowledgments:

### NASA MAST & Kepler Mission
> *"This paper/application includes data collected by the Kepler mission and obtained from the MAST data archive at the Space Telescope Science Institute (STScI). Funding for the Kepler mission is provided by the NASA Science Mission Directorate. STScI is operated by the Association of Universities for Research in Astronomy, Inc., under NASA contract NAS5-26555."*
>
> - Kepler Data DOI: `10.17909/T9488N`
> - TESS Data DOI (extension): `10.17909/t9-nmc8-f686`

### NASA Exoplanet Archive
> *"This research has made use of the NASA Exoplanet Archive, which is operated by the California Institute of Technology, under contract with the National Aeronautics and Space Administration under the Exoplanet Exploration Program."*
>
> - Planetary Systems Composite Parameters DOI: `10.26133/NEA12`

### Astronomy Software Attribution
- **Astropy**: Astropy Collaboration et al. (2013, 2018, 2022).
- **Lightkurve**: Lightkurve Collaboration et al. (2018), *Lightkurve: Kepler and TESS time series analysis in Python*.

## 3. Provenance Preservation

EXO-SCAN automatically embeds these licensing terms, source DOIs, `obsid`, `obs_id`, `mast_uri`, `source_url`, and SHA-256 digests in every `*.provenance.json` sidecar file stored alongside raw FITS files.
