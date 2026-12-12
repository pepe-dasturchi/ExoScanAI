"""Content-verified local cache for downloaded NASA FITS observations and provenance."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from app.acquisition.exceptions import DataValidationError


def compute_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def safe_resolve_within(base_dir: Path, *parts: str) -> Path:
    """Resolve a path strictly inside base_dir to prevent path traversal."""
    resolved_base = base_dir.resolve()
    candidate = resolved_base.joinpath(*parts).resolve()
    if candidate != resolved_base and not candidate.is_relative_to(resolved_base):
        raise DataValidationError(f"Unsafe path escape attempt outside {resolved_base}: {parts}")
    return candidate


class ObservationCache:
    """File-system cache backed by SHA-256 verification and cache_index.json."""

    def __init__(self, raw_dir: Path, ttl_hours: int = 720) -> None:
        self.raw_dir = raw_dir.resolve()
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.raw_dir / "cache_index.json"
        self.ttl = timedelta(hours=ttl_hours)

    def _load_index(self) -> dict[str, Any]:
        if not self.index_path.exists():
            return {"version": 1, "entries": {}}
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("entries"), dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
        return {"version": 1, "entries": {}}

    def _save_index(self, index: dict[str, Any]) -> None:
        tmp_path = self.index_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(index, indent=2, sort_keys=True), encoding="utf-8")
        tmp_path.replace(self.index_path)

    def target_dir(self, mission: str, target_slug: str) -> Path:
        mission_clean = "".join(c for c in mission.lower() if c.isalnum() or c in ("_", "-"))
        slug_clean = "".join(c for c in target_slug.lower() if c.isalnum() or c in ("_", "-"))
        path = safe_resolve_within(self.raw_dir, mission_clean, slug_clean)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def lookup(self, cache_key: str) -> dict[str, Any] | None:
        index = self._load_index()
        entry = index["entries"].get(cache_key)
        if not isinstance(entry, dict):
            return None

        fits_rel = entry.get("local_fits_path")
        prov_rel = entry.get("provenance_path")
        expected_sha = entry.get("sha256")
        cached_at_raw = entry.get("cached_at_utc")
        if not (fits_rel and prov_rel and expected_sha and cached_at_raw):
            return None

        try:
            cached_at = datetime.fromisoformat(cached_at_raw)
            if cached_at.tzinfo is None:
                cached_at = cached_at.replace(tzinfo=timezone.utc)
            if datetime.now(timezone.utc) - cached_at > self.ttl:
                return None
        except ValueError:
            return None

        fits_path = (self.raw_dir / fits_rel).resolve()
        prov_path = (self.raw_dir / prov_rel).resolve()
        if not str(fits_path).startswith(str(self.raw_dir) + "/") or not str(prov_path).startswith(
            str(self.raw_dir) + "/"
        ):
            return None
        if not fits_path.exists() or not prov_path.exists():
            return None

        actual_sha = compute_sha256(fits_path)
        if actual_sha != expected_sha:
            return None

        return {
            "fits_path": fits_path,
            "provenance_path": prov_path,
            "sha256": actual_sha,
        }

    def register(
        self,
        *,
        cache_key: str,
        fits_path: Path,
        provenance_path: Path,
        sha256: str,
        obs_id: str,
        mission: str,
    ) -> None:
        index = self._load_index()
        fits_rel = str(fits_path.resolve().relative_to(self.raw_dir))
        prov_rel = str(provenance_path.resolve().relative_to(self.raw_dir))
        index["entries"][cache_key] = {
            "obs_id": obs_id,
            "mission": mission,
            "local_fits_path": fits_rel,
            "provenance_path": prov_rel,
            "sha256": sha256,
            "cached_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        self._save_index(index)

    def list_cached_for_target(
        self,
        mission: str,
        target_slug: str,
        *,
        cadence: str | None = None,
        product_filename: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return verified cached FITS + provenance entries matching a mission and target_slug."""
        mission_clean = "".join(c for c in mission.lower() if c.isalnum() or c in ("_", "-"))
        slug_clean = "".join(c for c in target_slug.lower() if c.isalnum() or c in ("_", "-"))
        prefix = f"{mission_clean}/{slug_clean}/"
        index = self._load_index()
        matches: list[dict[str, Any]] = []
        for cache_key, entry in sorted(index.get("entries", {}).items()):
            if not isinstance(entry, dict):
                continue
            fits_rel = str(entry.get("local_fits_path") or "")
            if not fits_rel.startswith(prefix):
                continue
            verified = self.lookup(cache_key)
            if verified is None:
                continue
            try:
                prov_dict = json.loads(verified["provenance_path"].read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            fname = str(prov_dict.get("filename") or verified["fits_path"].name)
            if product_filename and fname != product_filename:
                continue
            entry_cadence = str(prov_dict.get("cadence_type") or "").lower()
            if cadence and cadence.lower() != "any" and entry_cadence and entry_cadence != cadence.lower():
                continue
            matches.append(
                {
                    "cache_key": cache_key,
                    "filename": fname,
                    "fits_path": verified["fits_path"],
                    "provenance_path": verified["provenance_path"],
                    "sha256": verified["sha256"],
                    "provenance": prov_dict,
                }
            )
        matches.sort(key=lambda item: item["filename"])
        return matches

