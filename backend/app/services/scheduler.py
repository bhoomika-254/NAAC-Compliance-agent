"""In-memory scheduler service for Phase 6 operational controls."""

from __future__ import annotations

from datetime import datetime, timedelta
import logging
from threading import Lock
import uuid

from app.models.schemas import SchedulerJobRequest, SchedulerJobResponse

logger = logging.getLogger(__name__)


class SchedulerService:
    """Manage scheduler jobs behind the API routes."""

    def __init__(self) -> None:
        self._jobs: dict[str, SchedulerJobResponse] = {}
        self._lock = Lock()

    def list_jobs(self) -> list[SchedulerJobResponse]:
        """Return scheduler jobs sorted by next run then name."""
        with self._lock:
            jobs = list(self._jobs.values())

        return sorted(
            jobs,
            key=lambda job: (
                job.next_run or datetime.max,
                job.job_name.lower(),
            ),
        )

    def create_job(self, request: SchedulerJobRequest) -> SchedulerJobResponse:
        """Create and store a new scheduler job."""
        if not request.job_name.strip():
            raise ValueError("Job name cannot be blank.")
        validate_cron_expression(request.cron_expression)
        now = datetime.utcnow()
        job = SchedulerJobResponse(
            job_id=str(uuid.uuid4()),
            job_name=request.job_name.strip(),
            cron_expression=request.cron_expression.strip(),
            enabled=request.enabled,
            target_url=request.target_url.strip() if request.target_url else None,
            last_run=None,
            next_run=estimate_next_run(request.cron_expression, now) if request.enabled else None,
            status="scheduled" if request.enabled else "paused",
        )

        with self._lock:
            self._jobs[job.job_id] = job

        logger.info("Created scheduler job '%s' with cron '%s'.", job.job_name, job.cron_expression)
        return job

    def delete_job(self, job_id: str) -> None:
        """Delete a job by id."""
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(job_id)
            deleted = self._jobs.pop(job_id)

        logger.info("Deleted scheduler job '%s'.", deleted.job_name)

    def toggle_job(self, job_id: str) -> SchedulerJobResponse:
        """Toggle one job between enabled and paused."""
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(job_id)

            current = self._jobs[job_id]
            enabled = not current.enabled
            updated = current.model_copy(
                update={
                    "enabled": enabled,
                    "next_run": estimate_next_run(current.cron_expression, datetime.utcnow()) if enabled else None,
                    "status": "scheduled" if enabled else "paused",
                }
            )
            self._jobs[job_id] = updated

        logger.info("Toggled scheduler job '%s' to enabled=%s.", updated.job_name, updated.enabled)
        return updated


def validate_cron_expression(cron_expression: str) -> None:
    """Perform lightweight validation for standard 5-field cron syntax."""
    parts = cron_expression.strip().split()

    if len(parts) != 5:
        raise ValueError("Cron expression must contain exactly 5 fields.")

    validators = [
        lambda value: _validate_cron_field(value, 0, 59),
        lambda value: _validate_cron_field(value, 0, 23),
        lambda value: _validate_cron_field(value, 1, 31),
        lambda value: _validate_cron_field(value, 1, 12),
        lambda value: _validate_cron_field(value, 0, 6),
    ]

    for part, validator in zip(parts, validators, strict=True):
        if not part:
            raise ValueError("Cron expression contains unsupported characters.")
        validator(part)


def estimate_next_run(cron_expression: str, now: datetime) -> datetime:
    """Estimate a next run time for common cron expressions."""
    minute, hour, day, month, weekday = cron_expression.strip().split()

    if minute.isdigit() and hour.isdigit() and day == month == weekday == "*":
        candidate = now.replace(
            hour=int(hour),
            minute=int(minute),
            second=0,
            microsecond=0,
        )
        if candidate <= now:
            candidate += timedelta(days=1)
        return candidate

    if minute.startswith("*/") and hour == day == month == weekday == "*":
        interval_minutes = max(1, int(minute[2:]))
        return now.replace(second=0, microsecond=0) + timedelta(minutes=interval_minutes)

    return now.replace(second=0, microsecond=0) + timedelta(days=1)


def _validate_cron_field(field: str, minimum: int, maximum: int) -> None:
    """Validate one cron field for simple wildcard, step, range, list, or integer syntax."""
    for token in field.split(","):
        token = token.strip()
        if not token:
            raise ValueError("Cron expression contains empty field segments.")

        if token == "*":
            continue

        if token.startswith("*/"):
            step = token[2:]
            if not step.isdigit() or int(step) <= 0:
                raise ValueError("Cron step values must be positive integers.")
            continue

        if "-" in token:
            start, end = token.split("-", maxsplit=1)
            if not (start.isdigit() and end.isdigit()):
                raise ValueError("Cron ranges must use numeric bounds.")
            start_value = int(start)
            end_value = int(end)
            if start_value > end_value or not (minimum <= start_value <= maximum) or not (
                minimum <= end_value <= maximum
            ):
                raise ValueError("Cron ranges are out of bounds.")
            continue

        if not token.isdigit():
            raise ValueError("Cron expression contains unsupported characters.")

        value = int(token)
        if not (minimum <= value <= maximum):
            raise ValueError("Cron expression contains values outside supported bounds.")
