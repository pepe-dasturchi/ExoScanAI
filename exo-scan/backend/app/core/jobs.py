"""Non-blocking asynchronous background job runner for FITS downloads and transit analysis."""

from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.core.logging import get_logger

logger = get_logger("jobs")


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class AnalysisJob:
    job_id: str
    job_type: str
    target: str
    status: JobStatus
    created_at_utc: str
    updated_at_utc: str
    progress_stage: str = "queued"
    progress_percent: int = 0
    progress_detail: str | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "job_type": self.job_type,
            "target": self.target,
            "status": self.status.value,
            "created_at_utc": self.created_at_utc,
            "updated_at_utc": self.updated_at_utc,
            "progress_stage": self.progress_stage,
            "progress_percent": self.progress_percent,
            "progress_detail": self.progress_detail,
            "result": self.result,
            "error": self.error,
            "metadata": self.metadata,
        }


class AsyncJobManager:
    """Execute long-running FITS download & transit analysis on a bounded worker pool."""

    def __init__(self, *, max_workers: int = 3, max_jobs: int = 128) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="exoscan-job")
        self._lock = threading.Lock()
        self._jobs: dict[str, AnalysisJob] = {}
        self._order: list[str] = []
        self._max_jobs = max_jobs

    def _jobs_dir(self) -> Path:
        jobs_dir = get_settings().processed_dir / "jobs"
        jobs_dir.mkdir(parents=True, exist_ok=True)
        return jobs_dir

    def _persist_job(self, job: AnalysisJob) -> None:
        try:
            jobs_dir = self._jobs_dir().resolve()
            out_path = (jobs_dir / f"{job.job_id}.json").resolve()
            if not str(out_path).startswith(str(jobs_dir) + "/"):
                return
            out_path.write_text(json.dumps(job.to_dict(), indent=2), encoding="utf-8")
        except Exception as exc:
            logger.warning("Failed persisting job state", extra={"structured": {"job_id": job.job_id, "error": str(exc)}})

    def submit(
        self,
        *,
        job_type: str,
        target: str,
        fn: Callable[[Callable[..., None]], dict[str, Any]],
        metadata: dict[str, Any] | None = None,
    ) -> AnalysisJob:
        now = datetime.now(timezone.utc).isoformat()
        job_id = uuid.uuid4().hex[:16]
        job = AnalysisJob(
            job_id=job_id,
            job_type=job_type,
            target=target,
            status=JobStatus.QUEUED,
            created_at_utc=now,
            updated_at_utc=now,
            progress_stage="queued",
            progress_percent=0,
            progress_detail="Job queued",
            metadata=metadata or {},
        )
        with self._lock:
            self._jobs[job_id] = job
            self._order.append(job_id)
            while len(self._order) > self._max_jobs:
                oldest = self._order.pop(0)
                self._jobs.pop(oldest, None)
        self._persist_job(job)

        def _update_stage(
            stage: str,
            percent: int | None = None,
            detail: str | None = None,
        ) -> None:
            with self._lock:
                job.progress_stage = stage
                if percent is not None:
                    job.progress_percent = max(0, min(100, int(percent)))
                if detail is not None:
                    job.progress_detail = detail
                job.updated_at_utc = datetime.now(timezone.utc).isoformat()

        def _runner() -> None:
            with self._lock:
                job.status = JobStatus.RUNNING
                job.progress_stage = "initializing"
                job.progress_percent = 5
                job.progress_detail = "Initializing pipeline worker"
                job.updated_at_utc = datetime.now(timezone.utc).isoformat()
            self._persist_job(job)
            try:
                output = fn(_update_stage)
                with self._lock:
                    job.status = JobStatus.COMPLETED
                    job.progress_stage = "completed"
                    job.progress_percent = 100
                    job.progress_detail = "Analysis complete"
                    job.result = output
                    job.updated_at_utc = datetime.now(timezone.utc).isoformat()
                logger.info(
                    "Async analysis job completed",
                    extra={"structured": {"job_id": job_id, "job_type": job_type, "target": target}},
                )
            except Exception as exc:
                with self._lock:
                    job.status = JobStatus.FAILED
                    job.progress_stage = "failed"
                    job.error = str(exc)
                    job.progress_detail = str(exc)
                    job.updated_at_utc = datetime.now(timezone.utc).isoformat()
                logger.error(
                    "Async analysis job failed",
                    extra={"structured": {"job_id": job_id, "job_type": job_type, "error": str(exc)}},
                )
            self._persist_job(job)

        self._executor.submit(_runner)
        return job

    def get(self, job_id: str) -> AnalysisJob | None:
        if not job_id.isalnum() or len(job_id) > 32:
            return None
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                return job
        jobs_dir = self._jobs_dir().resolve()
        candidate = (jobs_dir / f"{job_id}.json").resolve()
        if str(candidate).startswith(str(jobs_dir) + "/") and candidate.exists():
            raw = json.loads(candidate.read_text(encoding="utf-8"))
            return AnalysisJob(
                job_id=raw["job_id"],
                job_type=raw["job_type"],
                target=raw["target"],
                status=JobStatus(raw["status"]),
                created_at_utc=raw["created_at_utc"],
                updated_at_utc=raw["updated_at_utc"],
                progress_stage=raw.get("progress_stage", "unknown"),
                progress_percent=int(raw.get("progress_percent", 0)),
                progress_detail=raw.get("progress_detail"),
                result=raw.get("result"),
                error=raw.get("error"),
                metadata=raw.get("metadata", {}),
            )
        return None


_JOB_MANAGER = AsyncJobManager()


def get_job_manager() -> AsyncJobManager:
    return _JOB_MANAGER
