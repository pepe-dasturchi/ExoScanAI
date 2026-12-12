# Kepler Photometry & KOI Catalog Reference Notes

## Photometry Columns (`LIGHTCURVE` FITS HDU)

- **`SAP_FLUX`**: Simple Aperture Photometry flux (raw summed electrons per second inside the optimal photometric aperture). Contains long-term spacecraft pointing drift, thermal focus changes, and quarter-to-quarter discontinuities.
- **`PDCSAP_FLUX`**: Pre-search Data Conditioning SAP flux. Corrected by the Kepler Science Operations Center (SOC) Cotrending Basis Vectors (CBVs) to remove systematic instrumental trends while preserving astrophysical transits.
- **`QUALITY`**: 32-bit integer bitmask flagging thruster firings, attitude tweaks, reaction wheel zero-crossings, cosmic rays, and Argabrightening events. Standard ML pipelines mask cadences with `QUALITY != 0` or select specific critical bits.

## Starter Kepler Seed Targets

1. **Kepler-10 (`KIC 11904151`)**: Benchmark rocky super-Earth (`Kepler-10 b`, P = 0.8375 d) + `Kepler-10 c` (45.29 d).
2. **Kepler-22 (`KIC 10593626`)**: First habitable-zone planet around a G-type star (`Kepler-22 b`, P = 289.86 d).
3. **Kepler-186 (`KIC 8120608`)**: Five-planet M1 dwarf system (`Kepler-186 f` in habitable zone).
4. **Kepler-62 (`KIC 9002278`)**: Five-planet K2 dwarf system (`Kepler-62 e` & `62 f`).
5. **TrES-2 b (`KIC 11446443`)**: High-SNR hot Jupiter for pipeline transit-depth calibration.
6. **HAT-P-7 b (`KIC 10666592`)**: Bright Kepler target exhibiting primary transit, secondary eclipse, and phase variations.
