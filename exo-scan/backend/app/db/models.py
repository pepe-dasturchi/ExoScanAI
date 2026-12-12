"""SQLAlchemy 2.0 ORM models for PostgreSQL persistence of targets and observation provenance."""

from __future__ import annotations

from datetime import datetime, timezone

try:
    from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
    from sqlalchemy.dialects.postgresql import JSONB
    from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
    from sqlalchemy.types import JSON

    SQLALCHEMY_AVAILABLE = True
except ImportError:
    SQLALCHEMY_AVAILABLE = False


if SQLALCHEMY_AVAILABLE:

    class Base(DeclarativeBase):
        """Declarative base for EXO-SCAN relational schema."""

    class AstronomicalTarget(Base):
        """Resolved astronomical star/exoplanet host target."""

        __tablename__ = "astronomical_targets"

        id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
        canonical_name: Mapped[str] = mapped_column(String(128), unique=True, index=True)
        kic_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
        tic_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
        ra_deg: Mapped[float | None] = mapped_column(Float, nullable=True)
        dec_deg: Mapped[float | None] = mapped_column(Float, nullable=True)
        stellar_teff_k: Mapped[float | None] = mapped_column(Float, nullable=True)
        stellar_radius_solar: Mapped[float | None] = mapped_column(Float, nullable=True)
        stellar_mass_solar: Mapped[float | None] = mapped_column(Float, nullable=True)
        distance_pc: Mapped[float | None] = mapped_column(Float, nullable=True)
        exoplanet_metadata: Mapped[dict] = mapped_column(
            JSON().with_variant(JSONB, "postgresql"), default=dict
        )
        created_at: Mapped[datetime] = mapped_column(
            DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
        )

        observations: Mapped[list[ObservationRecord]] = relationship(
            back_populates="target", cascade="all, delete-orphan"
        )

    class ObservationRecord(Base):
        """Individual mission observation & local raw cache provenance record."""

        __tablename__ = "observation_records"
        __table_args__ = (UniqueConstraint("mission", "obs_id", "filename", name="uq_obs_file"),)

        id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
        target_id: Mapped[int] = mapped_column(
            ForeignKey("astronomical_targets.id", ondelete="CASCADE"), index=True
        )
        mission: Mapped[str] = mapped_column(String(32), index=True)
        obsid: Mapped[int] = mapped_column(Integer, index=True)
        obs_id: Mapped[str] = mapped_column(String(128), index=True)
        filename: Mapped[str] = mapped_column(String(255))
        cadence_type: Mapped[str] = mapped_column(String(32))
        quarter_or_sector: Mapped[int | None] = mapped_column(Integer, nullable=True)
        t_min_mjd: Mapped[float | None] = mapped_column(Float, nullable=True)
        t_max_mjd: Mapped[float | None] = mapped_column(Float, nullable=True)
        t_exptime_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
        local_raw_path: Mapped[str] = mapped_column(Text)
        provenance_path: Mapped[str] = mapped_column(Text)
        source_url: Mapped[str] = mapped_column(Text)
        sha256: Mapped[str] = mapped_column(String(64), index=True)
        file_size_bytes: Mapped[int] = mapped_column(Integer)
        provenance_payload: Mapped[dict] = mapped_column(
            JSON().with_variant(JSONB, "postgresql"), default=dict
        )
        acquired_at: Mapped[datetime] = mapped_column(
            DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
        )

        target: Mapped[AstronomicalTarget] = relationship(back_populates="observations")
