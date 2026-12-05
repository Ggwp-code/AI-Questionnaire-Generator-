"""Record when a faculty member hides a topic; rebuilding an outline never changes it."""
import sqlalchemy as sa
from alembic import op

import tribunal.db.types

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("topics", sa.Column("hidden_at", tribunal.db.types.UTCDateTime(timezone=True), nullable=True))


def downgrade() -> None:
    op.drop_column("topics", "hidden_at")
