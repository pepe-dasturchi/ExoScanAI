"""FITS light curve parser supporting Astropy/Lightkurve with a pure-Python IEEE-754 fallback."""

from __future__ import annotations

import math
import re
import struct
from pathlib import Path
from typing import Any

from app.acquisition.exceptions import DataValidationError
from app.acquisition.models import LightCurveData

FITS_BLOCK_SIZE = 2880
CARD_LENGTH = 80
CARDS_PER_BLOCK = FITS_BLOCK_SIZE // CARD_LENGTH

_TFORM_RE = re.compile(r"^(\d*)([A-Z])(.*)$")


def _parse_fits_card(card: str) -> tuple[str, Any] | None:
    keyword = card[:8].strip()
    if not keyword or keyword in ("COMMENT", "HISTORY", ""):
        return None
    if keyword == "END":
        return ("END", None)
    if card[8:10] != "= ":
        return None
    raw_value = card[10:]
    in_quote = False
    value_chars: list[str] = []
    i = 0
    while i < len(raw_value):
        ch = raw_value[i]
        if ch == "'":
            if in_quote and i + 1 < len(raw_value) and raw_value[i + 1] == "'":
                value_chars.append("'")
                i += 2
                continue
            in_quote = not in_quote
            value_chars.append(ch)
        elif ch == "/" and not in_quote:
            break
        else:
            value_chars.append(ch)
        i += 1
    val_str = "".join(value_chars).strip()
    if not val_str:
        return (keyword, "")
    if val_str.startswith("'") and val_str.endswith("'"):
        return (keyword, val_str[1:-1].strip())
    if val_str == "T":
        return (keyword, True)
    if val_str == "F":
        return (keyword, False)
    try:
        if any(c in val_str for c in (".", "e", "E", "d", "D")):
            return (keyword, float(val_str.replace("D", "E").replace("d", "e")))
        return (keyword, int(val_str))
    except ValueError:
        return (keyword, val_str)


def _read_header(data: bytes, offset: int) -> tuple[dict[str, Any], int]:
    headers: dict[str, Any] = {}
    pos = offset
    while pos + FITS_BLOCK_SIZE <= len(data):
        block = data[pos : pos + FITS_BLOCK_SIZE]
        pos += FITS_BLOCK_SIZE
        found_end = False
        for i in range(CARDS_PER_BLOCK):
            card = block[i * CARD_LENGTH : (i + 1) * CARD_LENGTH].decode("ascii", errors="replace")
            parsed = _parse_fits_card(card)
            if parsed is None:
                continue
            key, val = parsed
            if key == "END":
                found_end = True
                break
            headers[key] = val
        if found_end:
            return headers, pos
    raise DataValidationError("Malformed FITS header: END card not found")


def _tform_spec(tform: str) -> tuple[str, int]:
    match = _TFORM_RE.match(tform.strip())
    if not match:
        raise DataValidationError(f"Unsupported FITS BINTABLE TFORM: {tform!r}")
    count = int(match.group(1)) if match.group(1) else 1
    code = match.group(2)
    if code == "D":
        return (f">{count}d" if count > 1 else ">d", 8 * count)
    if code == "E":
        return (f">{count}f" if count > 1 else ">f", 4 * count)
    if code == "J":
        return (f">{count}i" if count > 1 else ">i", 4 * count)
    if code == "K":
        return (f">{count}q" if count > 1 else ">q", 8 * count)
    if code == "I":
        return (f">{count}h" if count > 1 else ">h", 2 * count)
    if code == "B":
        return (f">{count}B" if count > 1 else ">B", 1 * count)
    if code == "L":
        return (f">{count}b" if count > 1 else ">b", 1 * count)
    if code == "A":
        return (f"{count}s", count)
    if code == "X":
        nbytes = (count + 7) // 8
        return (f"{nbytes}s", nbytes)
    raise DataValidationError(f"Unsupported FITS BINTABLE code {code!r} in {tform!r}")


def _padded_data_size(headers: dict[str, Any]) -> int:
    naxis = int(headers.get("NAXIS", 0))
    if naxis == 0:
        return 0
    bitpix = abs(int(headers.get("BITPIX", 8))) // 8
    total_elements = 1
    for axis_idx in range(1, naxis + 1):
        total_elements *= int(headers.get(f"NAXIS{axis_idx}", 0))
    pcount = int(headers.get("PCOUNT", 0))
    gcount = int(headers.get("GCOUNT", 1))
    raw_bytes = bitpix * gcount * (pcount + total_elements)
    if raw_bytes == 0:
        return 0
    return ((raw_bytes + FITS_BLOCK_SIZE - 1) // FITS_BLOCK_SIZE) * FITS_BLOCK_SIZE


def _clean_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    if math.isnan(f) or math.isinf(f):
        return None
    return f


def _parse_with_astropy(fits_path: Path) -> LightCurveData:
    from astropy.io import fits

    with fits.open(fits_path, memmap=False) as hdul:
        primary_headers = {
            k: v for k, v in hdul[0].header.items() if k not in ("COMMENT", "HISTORY", "")
        }
        lc_hdu = hdul["LIGHTCURVE"] if "LIGHTCURVE" in hdul else hdul[1]
        lc_headers = {
            k: v for k, v in lc_hdu.header.items() if k not in ("COMMENT", "HISTORY", "")
        }
        table = lc_hdu.data
        names = set(table.names or [])

        raw_time = table["TIME"] if "TIME" in names else []
        raw_pdc = table["PDCSAP_FLUX"] if "PDCSAP_FLUX" in names else []
        raw_pdc_err = table["PDCSAP_FLUX_ERR"] if "PDCSAP_FLUX_ERR" in names else []
        raw_sap = table["SAP_FLUX"] if "SAP_FLUX" in names else []
        raw_qual = table["QUALITY"] if "QUALITY" in names else []

        return _build_lightcurve_data(
            filename=fits_path.name,
            primary_headers=primary_headers,
            lc_headers=lc_headers,
            raw_time=raw_time,
            raw_pdc=raw_pdc,
            raw_pdc_err=raw_pdc_err,
            raw_sap=raw_sap,
            raw_qual=raw_qual,
            parser_engine="astropy",
        )


def _parse_pure_python(fits_path: Path) -> LightCurveData:
    raw = fits_path.read_bytes()
    if len(raw) < FITS_BLOCK_SIZE or not raw[:6] == b"SIMPLE":
        raise DataValidationError(f"{fits_path.name} is not a valid FITS file")

    primary_headers, pos = _read_header(raw, 0)
    pos += _padded_data_size(primary_headers)

    lc_headers: dict[str, Any] | None = None
    lc_data_offset = 0
    while pos < len(raw):
        ext_headers, data_pos = _read_header(raw, pos)
        ext_size = _padded_data_size(ext_headers)
        if ext_headers.get("XTENSION") == "BINTABLE" and (
            ext_headers.get("EXTNAME") == "LIGHTCURVE" or lc_headers is None
        ):
            lc_headers = ext_headers
            lc_data_offset = data_pos
            if ext_headers.get("EXTNAME") == "LIGHTCURVE":
                break
        pos = data_pos + ext_size

    if lc_headers is None:
        raise DataValidationError(f"No LIGHTCURVE BINTABLE extension found in {fits_path.name}")

    n_rows = int(lc_headers.get("NAXIS2", 0))
    row_bytes = int(lc_headers.get("NAXIS1", 0))
    tfields = int(lc_headers.get("TFIELDS", 0))

    col_offsets: dict[str, tuple[int, str]] = {}
    cursor = 0
    for idx in range(1, tfields + 1):
        name = str(lc_headers.get(f"TTYPE{idx}", f"COL{idx}")).strip()
        tform = str(lc_headers.get(f"TFORM{idx}", "")).strip()
        fmt, size = _tform_spec(tform)
        col_offsets[name] = (cursor, fmt)
        cursor += size

    if cursor != row_bytes:
        raise DataValidationError(
            f"FITS row byte mismatch in {fits_path.name}: expected {row_bytes}, parsed {cursor}"
        )

    needed = [
        name
        for name in ("TIME", "PDCSAP_FLUX", "PDCSAP_FLUX_ERR", "SAP_FLUX", "QUALITY")
        if name in col_offsets
    ]
    extracted: dict[str, list[Any]] = {name: [] for name in needed}
    structs = {name: struct.Struct(col_offsets[name][1]) for name in needed}
    offsets = {name: col_offsets[name][0] for name in needed}

    for r in range(n_rows):
        base = lc_data_offset + r * row_bytes
        if base + row_bytes > len(raw):
            break
        for name in needed:
            extracted[name].append(structs[name].unpack_from(raw, base + offsets[name])[0])

    return _build_lightcurve_data(
        filename=fits_path.name,
        primary_headers=primary_headers,
        lc_headers=lc_headers,
        raw_time=extracted.get("TIME", []),
        raw_pdc=extracted.get("PDCSAP_FLUX", []),
        raw_pdc_err=extracted.get("PDCSAP_FLUX_ERR", []),
        raw_sap=extracted.get("SAP_FLUX", []),
        raw_qual=extracted.get("QUALITY", []),
        parser_engine="python-fits",
    )


def _build_lightcurve_data(
    *,
    filename: str,
    primary_headers: dict[str, Any],
    lc_headers: dict[str, Any],
    raw_time: Any,
    raw_pdc: Any,
    raw_pdc_err: Any,
    raw_sap: Any,
    raw_qual: Any,
    parser_engine: str,
) -> LightCurveData:
    time_list: list[float] = []
    pdc_list: list[float | None] = []
    pdc_err_list: list[float | None] = []
    sap_list: list[float | None] = []
    qual_list: list[int] = []

    total = len(raw_time)
    valid = 0
    missing = 0

    for idx in range(total):
        t_val = _clean_float(raw_time[idx])
        if t_val is None:
            missing += 1
            continue
        pdc_val = _clean_float(raw_pdc[idx]) if idx < len(raw_pdc) else None
        pdc_err_val = _clean_float(raw_pdc_err[idx]) if idx < len(raw_pdc_err) else None
        sap_val = _clean_float(raw_sap[idx]) if idx < len(raw_sap) else None
        qual_val = int(raw_qual[idx]) if idx < len(raw_qual) else 0

        if pdc_val is None and sap_val is None:
            missing += 1
        else:
            valid += 1

        time_list.append(t_val)
        pdc_list.append(pdc_val)
        pdc_err_list.append(pdc_err_val)
        sap_list.append(sap_val)
        qual_list.append(qual_val)

    bjdrefi = primary_headers.get("BJDREFI", lc_headers.get("BJDREFI"))
    bjdreff = primary_headers.get("BJDREFF", lc_headers.get("BJDREFF", 0.0))
    bjd_ref = (float(bjdrefi) + float(bjdreff)) if bjdrefi is not None else None

    mission = str(primary_headers.get("MISSION") or primary_headers.get("TELESCOP") or "Kepler")
    target_name = str(primary_headers.get("OBJECT") or "")
    kic_raw = primary_headers.get("KEPLERID")
    kic_id = int(kic_raw) if kic_raw is not None else None

    q_raw = primary_headers.get("QUARTER", primary_headers.get("SECTOR"))
    quarter_or_sector = int(q_raw) if q_raw is not None else None

    date_obs = lc_headers.get("DATE-OBS") or primary_headers.get("DATE-OBS")
    date_end = lc_headers.get("DATE-END") or primary_headers.get("DATE-END")

    return LightCurveData(
        filename=filename,
        mission=mission,
        target_name=target_name,
        kic_id=kic_id,
        quarter_or_sector=quarter_or_sector,
        bjd_ref=bjd_ref,
        date_obs_utc=str(date_obs) if date_obs else None,
        date_end_utc=str(date_end) if date_end else None,
        flux_unit=str(lc_headers.get("TUNIT8") or lc_headers.get("TUNIT4") or "e-/s"),
        time_unit=str(lc_headers.get("TIMEUNIT") or "d"),
        parser_engine=parser_engine,
        total_cadences=total,
        valid_cadences=valid,
        missing_cadences=missing,
        time=time_list,
        pdcsap_flux=pdc_list,
        pdcsap_flux_err=pdc_err_list,
        sap_flux=sap_list,
        quality=qual_list,
        primary_headers=_serialize_headers(primary_headers),
        lightcurve_headers=_serialize_headers(lc_headers),
    )


def _serialize_headers(headers: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in headers.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[str(k)] = v
        else:
            out[str(k)] = str(v)
    return out


def parse_lightcurve_fits(fits_path: Path, prefer_astropy: bool = True) -> LightCurveData:
    """Parse a Kepler/TESS light curve FITS file using Astropy if installed, else pure Python."""
    if not fits_path.exists():
        raise DataValidationError(f"FITS file does not exist: {fits_path}")

    if prefer_astropy:
        try:
            return _parse_with_astropy(fits_path)
        except ImportError:
            pass
    return _parse_pure_python(fits_path)
