"""Course code on subjects and exam title on papers, for the exam-paper header."""
import sqlalchemy as sa
from alembic import op

revision = "0011"
down_revision = "0010"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("subjects", sa.Column("course_code", sa.String(50), nullable=True))
    op.add_column("papers", sa.Column("exam_title", sa.String(200), nullable=True))


def downgrade() -> None:
    op.drop_column("papers", "exam_title")
    op.drop_column("subjects", "course_code")
