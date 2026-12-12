"""Initial astronomical_targets and observation_records schema.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-07 00:00:00
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    json_type = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")

    op.create_table(
        "astronomical_targets",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("canonical_name", sa.String(length=128), nullable=False),
        sa.Column("kic_id", sa.Integer(), nullable=True),
        sa.Column("tic_id", sa.Integer(), nullable=True),
        sa.Column("ra_deg", sa.Float(), nullable=True),
        sa.Column("dec_deg", sa.Float(), nullable=True),
        sa.Column("stellar_teff_k", sa.Float(), nullable=True),
        sa.Column("stellar_radius_solar", sa.Float(), nullable=True),
        sa.Column("stellar_mass_solar", sa.Float(), nullable=True),
        sa.Column("distance_pc", sa.Float(), nullable=True),
        sa.Column("exoplanet_metadata", json_type, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("canonical_name"),
    )
    op.create_index("ix_astronomical_targets_canonical_name", "astronomical_targets", ["canonical_name"], unique=True)
    op.create_index("ix_astronomical_targets_kic_id", "astronomical_targets", ["kic_id"], unique=False)
    op.create_index("ix_astronomical_targets_tic_id", "astronomical_targets", ["tic_id"], unique=False)

    op.create_table(
        "observation_records",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("target_id", sa.Integer(), nullable=False),
        sa.Column("mission", sa.String(length=32), nullable=False),
        sa.Column("obsid", sa.Integer(), nullable=False),
        sa.Column("obs_id", sa.String(length=128), nullable=False),
        sa.Column("filename", sa.String(length=255), nullable=False),
        sa.Column("cadence_type", sa.String(length=32), nullable=False),
        sa.Column("quarter_or_sector", sa.Integer(), nullable=True),
        sa.Column("t_min_mjd", sa.Float(), nullable=True),
        sa.Column("t_max_mjd", sa.Float(), nullable=True),
        sa.Column("t_exptime_sec", sa.Float(), nullable=True),
        sa.Column("local_raw_path", sa.Text(), nullable=False),
        sa.Column("provenance_path", sa.Text(), nullable=False),
        sa.Column("source_url", sa.Text(), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("file_size_bytes", sa.Integer(), nullable=False),
        sa.Column("provenance_payload", json_type, nullable=False),
        sa.Column("acquired_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["target_id"], ["astronomical_targets.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("mission", "obs_id", "filename", name="uq_obs_file"),
    )
    op.create_index("ix_observation_records_target_id", "observation_records", ["target_id"], unique=False)
    op.create_index("ix_observation_records_mission", "observation_records", ["mission"], unique=False)
    op.create_index("ix_observation_records_obsid", "observation_records", ["obsid"], unique=False)
    op.create_index("ix_observation_records_obs_id", "observation_records", ["obs_id"], unique=False)
    op.create_index("ix_observation_records_sha256", "observation_records", ["sha256"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_observation_records_sha256", table_name="observation_records")
    op.drop_index("ix_observation_records_obs_id", table_name="observation_records")
    op.drop_index("ix_observation_records_obsid", table_name="observation_records")
    op.drop_index("ix_observation_records_mission", table_name="observation_records")
    op.drop_index("ix_observation_records_target_id", table_name="observation_records")
    op.drop_table("observation_records")

    op.drop_index("ix_astronomical_targets_tic_id", table_name="astronomical_targets")
    op.drop_index("ix_astronomical_targets_kic_id", table_name="astronomical_targets")
    op.drop_index("ix_astronomical_targets_canonical_name", table_name="astronomical_targets")
    op.drop_table("astronomical_targets")
