"""add smokehouse access keys and device ownership (Component 3)

Revision ID: a7f3c2d91b45
Revises: d3c7f1a9b2e4
Create Date: 2026-11-29 18:00:00.000000

Component 3 only (approved by the project owner on 2026-11-29):
  - smokehouse_access_keys: admin-issued per-smokehouse access keys. Only a
    SHA-256 hash of each key is stored; the key itself is shown once.
  - smokehouse_devices.smokehouse_id: the smokehouse that owns a device
    (nullable: existing devices have no owner until an admin sets one).

No rows are inserted or updated and nothing existing is dropped. Smokehouse
IDs are stored exactly as given (case-sensitive), like smokehouse_batches.
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "a7f3c2d91b45"
down_revision: Union[str, Sequence[str], None] = "d3c7f1a9b2e4"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "smokehouse_access_keys",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("smokehouse_id", sa.String(length=50), nullable=False),
        sa.Column("key_hash", sa.String(length=64), nullable=False),
        sa.Column("key_prefix", sa.String(length=16), nullable=False),
        sa.Column("label", sa.String(length=100), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint("key_hash", name="uq_smokehouse_access_keys_key_hash"),
        sa.CheckConstraint("char_length(btrim(smokehouse_id)) > 0", name="ck_smokehouse_access_keys_smokehouse_id"),
        sa.CheckConstraint("key_hash ~ '^[0-9a-f]{64}$'", name="ck_smokehouse_access_keys_key_hash_hex"),
        sa.CheckConstraint("revoked_at IS NULL OR revoked_at >= created_at", name="ck_smokehouse_access_keys_revoked_after_created"),
    )
    op.create_index("ix_smokehouse_access_keys_smokehouse_id", "smokehouse_access_keys", ["smokehouse_id"])

    op.add_column("smokehouse_devices", sa.Column("smokehouse_id", sa.String(length=50), nullable=True))
    op.create_check_constraint(
        "ck_smokehouse_devices_smokehouse_id",
        "smokehouse_devices",
        "smokehouse_id IS NULL OR char_length(btrim(smokehouse_id)) > 0",
    )
    op.create_index("ix_smokehouse_devices_smokehouse_id", "smokehouse_devices", ["smokehouse_id"])


def downgrade() -> None:
    """Drops all access keys and device ownership (keys must then be reissued)."""

    op.drop_index("ix_smokehouse_devices_smokehouse_id", table_name="smokehouse_devices")
    op.drop_constraint("ck_smokehouse_devices_smokehouse_id", "smokehouse_devices", type_="check")
    op.drop_column("smokehouse_devices", "smokehouse_id")
    op.drop_index("ix_smokehouse_access_keys_smokehouse_id", table_name="smokehouse_access_keys")
    op.drop_table("smokehouse_access_keys")
