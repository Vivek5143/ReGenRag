"""Scope sessions and evaluation history to accounts. Legacy rows stay unassigned."""

import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    for table in ("sessions", "evaluation_datasets"):
        op.add_column(table, sa.Column("owner_id", sa.String(64), nullable=True))
        op.create_index(f"ix_{table}_owner_id", table, ["owner_id"])
    op.add_column("evaluation_runs", sa.Column(
        "background_job", sa.Boolean(), nullable=False, server_default=sa.false(),
    ))


def downgrade() -> None:
    op.drop_column("evaluation_runs", "background_job")
    for table in ("evaluation_datasets", "sessions"):
        op.drop_index(f"ix_{table}_owner_id", table_name=table)
        op.drop_column(table, "owner_id")
