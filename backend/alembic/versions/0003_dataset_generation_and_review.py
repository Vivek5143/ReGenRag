"""add dataset generation and human review columns

Extends evaluation_datasets and evaluation_questions with AI-assisted
PDF-to-dataset generation metadata and mandatory review/approval states,
plus CONCEPTUAL and REASONING values on evaluation_category.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-29
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()

    # PostgreSQL requires ALTER TYPE outside a transaction block on older
    # versions; autocommit_block handles this cleanly.
    with op.get_context().autocommit_block():
        op.execute("ALTER TYPE evaluation_category ADD VALUE IF NOT EXISTS 'CONCEPTUAL'")
        op.execute("ALTER TYPE evaluation_category ADD VALUE IF NOT EXISTS 'REASONING'")

    dataset_gen_status = sa.Enum(
        "NONE", "GENERATING", "COMPLETED", "PARTIAL", "FAILED",
        name="dataset_generation_status",
    )
    question_gen_status = sa.Enum(
        "MANUAL", "GENERATED", "FAILED",
        name="question_generation_status",
    )
    question_review_status = sa.Enum(
        "PENDING_REVIEW", "APPROVED", "REJECTED", "NEEDS_CORRECTION",
        name="question_review_status",
    )
    dataset_gen_status.create(bind, checkfirst=True)
    question_gen_status.create(bind, checkfirst=True)
    question_review_status.create(bind, checkfirst=True)

    op.add_column(
        "evaluation_datasets",
        sa.Column("source_filename", sa.String(255), nullable=True),
    )
    op.add_column(
        "evaluation_datasets",
        sa.Column(
            "generation_status",
            dataset_gen_status,
            nullable=False,
            server_default="NONE",
        ),
    )
    op.add_column(
        "evaluation_datasets",
        sa.Column("generation_config", postgresql.JSONB(), nullable=True),
    )
    op.add_column(
        "evaluation_datasets",
        sa.Column("generation_stats", postgresql.JSONB(), nullable=True),
    )
    op.add_column(
        "evaluation_datasets",
        sa.Column("generation_error", sa.Text(), nullable=True),
    )

    op.add_column(
        "evaluation_questions",
        sa.Column("supporting_evidence", postgresql.JSONB(), nullable=True),
    )
    op.add_column(
        "evaluation_questions",
        sa.Column(
            "is_ai_generated",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
    )
    op.add_column(
        "evaluation_questions",
        sa.Column(
            "generation_status",
            question_gen_status,
            nullable=False,
            server_default="MANUAL",
        ),
    )
    op.add_column(
        "evaluation_questions",
        sa.Column(
            "review_status",
            question_review_status,
            nullable=False,
            server_default="APPROVED",
        ),
    )
    op.add_column(
        "evaluation_questions",
        sa.Column("reviewer_notes", sa.Text(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("evaluation_questions", "reviewer_notes")
    op.drop_column("evaluation_questions", "review_status")
    op.drop_column("evaluation_questions", "generation_status")
    op.drop_column("evaluation_questions", "is_ai_generated")
    op.drop_column("evaluation_questions", "supporting_evidence")

    op.drop_column("evaluation_datasets", "generation_error")
    op.drop_column("evaluation_datasets", "generation_stats")
    op.drop_column("evaluation_datasets", "generation_config")
    op.drop_column("evaluation_datasets", "generation_status")
    op.drop_column("evaluation_datasets", "source_filename")

    bind = op.get_bind()
    for enum_name in (
        "question_review_status",
        "question_generation_status",
        "dataset_generation_status",
    ):
        sa.Enum(name=enum_name).drop(bind, checkfirst=True)
