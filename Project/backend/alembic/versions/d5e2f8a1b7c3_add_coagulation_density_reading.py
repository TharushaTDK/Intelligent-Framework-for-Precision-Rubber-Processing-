"""add coagulation density reading

Revision ID: d5e2f8a1b7c3
Revises: b8e2d4f6a1c3
Create Date: 2026-12-01 10:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'd5e2f8a1b7c3'
down_revision: Union[str, Sequence[str], None] = 'b8e2d4f6a1c3'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column('coagulation_recommendations', sa.Column('diluted_latex_density_g_cm3', sa.Float(), nullable=True))
    op.add_column('coagulation_recommendations', sa.Column('latex_temperature_c', sa.Float(), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column('coagulation_recommendations', 'latex_temperature_c')
    op.drop_column('coagulation_recommendations', 'diluted_latex_density_g_cm3')
