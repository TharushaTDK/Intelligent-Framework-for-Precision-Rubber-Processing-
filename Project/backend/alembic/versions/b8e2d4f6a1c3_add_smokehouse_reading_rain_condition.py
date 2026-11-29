"""add optional rain condition to smokehouse readings (Component 3)

Revision ID: b8e2d4f6a1c3
Revises: a7f3c2d91b45
Create Date: 2026-11-30 01:00:00.000000

Component 3 only (requested by the project owner on 2026-11-30):
  - smokehouse_readings.rain_condition: the outdoor rain condition the user
    optionally entered with a reading (No Rain / Light Rain / Moderate Rain /
    Heavy Rain). NULL means "not entered" (all existing rows, and every
    automatic ESP32 reading). The models treat NULL as unknown.

No rows are inserted or updated and nothing existing is dropped.
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "b8e2d4f6a1c3"
down_revision: Union[str, Sequence[str], None] = "a7f3c2d91b45"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "smokehouse_readings",
        sa.Column("rain_condition", sa.String(length=20), nullable=True),
    )
    op.create_check_constraint(
        "ck_smokehouse_readings_rain_condition",
        "smokehouse_readings",
        "rain_condition IS NULL OR rain_condition IN "
        "('No Rain', 'Light Rain', 'Moderate Rain', 'Heavy Rain')",
    )


def downgrade() -> None:
    op.drop_constraint(
        "ck_smokehouse_readings_rain_condition",
        "smokehouse_readings",
        type_="check",
    )
    op.drop_column("smokehouse_readings", "rain_condition")
