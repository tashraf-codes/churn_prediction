"""v2 schema: customer_data, training_jobs, restructure training_runs

Revision ID: a1b2c3d4e5f6
Revises: f84e4799ed71
Create Date: 2026-05-03 00:00:00.000000
"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = 'a1b2c3d4e5f6'
down_revision: Union[str, Sequence[str], None] = 'f84e4799ed71'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        'customer_data',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('customer_id', sa.String(), nullable=False),
        sa.Column('gender', sa.String(), nullable=True),
        sa.Column('senior_citizen', sa.Integer(), nullable=True),
        sa.Column('partner', sa.String(), nullable=True),
        sa.Column('dependents', sa.String(), nullable=True),
        sa.Column('tenure', sa.Integer(), nullable=True),
        sa.Column('phone_service', sa.String(), nullable=True),
        sa.Column('multiple_lines', sa.String(), nullable=True),
        sa.Column('internet_service', sa.String(), nullable=True),
        sa.Column('online_security', sa.String(), nullable=True),
        sa.Column('online_backup', sa.String(), nullable=True),
        sa.Column('device_protection', sa.String(), nullable=True),
        sa.Column('tech_support', sa.String(), nullable=True),
        sa.Column('streaming_tv', sa.String(), nullable=True),
        sa.Column('streaming_movies', sa.String(), nullable=True),
        sa.Column('contract', sa.String(), nullable=True),
        sa.Column('paperless_billing', sa.String(), nullable=True),
        sa.Column('payment_method', sa.String(), nullable=True),
        sa.Column('monthly_charges', sa.Float(), nullable=True),
        sa.Column('total_charges', sa.Float(), nullable=True),
        sa.Column('churn', sa.String(), nullable=True),
        sa.Column('split', sa.String(), nullable=False, server_default='train_test'),
        sa.Column('created_at', sa.DateTime(), nullable=True),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('customer_id'),
    )
    op.create_index('ix_customer_data_id', 'customer_data', ['id'])
    op.create_index('ix_customer_data_customer_id', 'customer_data', ['customer_id'])

    op.create_table(
        'training_jobs',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('job_id', sa.String(), nullable=False),
        sa.Column('status', sa.String(), nullable=True, server_default='pending'),
        sa.Column('config', sa.JSON(), nullable=True),
        sa.Column('best_model_name', sa.String(), nullable=True),
        sa.Column('best_artifact_path', sa.String(), nullable=True),
        sa.Column('error_message', sa.Text(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=True),
        sa.Column('updated_at', sa.DateTime(), nullable=True),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('job_id'),
    )
    op.create_index('ix_training_jobs_id', 'training_jobs', ['id'])
    op.create_index('ix_training_jobs_job_id', 'training_jobs', ['job_id'])

    op.drop_index('ix_training_runs_id', table_name='training_runs')
    op.drop_table('training_runs')

    op.create_table(
        'training_runs',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('job_id', sa.String(), sa.ForeignKey('training_jobs.job_id'), nullable=False),
        sa.Column('model_name', sa.String(), nullable=False),
        sa.Column('metrics', sa.JSON(), nullable=False),
        sa.Column('artifact_path', sa.String(), nullable=False),
        sa.Column('study_plots', sa.JSON(), nullable=True),
        sa.Column('is_active', sa.Boolean(), nullable=True, server_default='false'),
        sa.Column('created_at', sa.DateTime(), nullable=True),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_training_runs_id', 'training_runs', ['id'])
    op.create_index('ix_training_runs_job_id', 'training_runs', ['job_id'])

    op.add_column('inference_logs', sa.Column('mode', sa.String(), nullable=True, server_default='single'))


def downgrade() -> None:
    op.drop_column('inference_logs', 'mode')

    op.drop_index('ix_training_runs_job_id', table_name='training_runs')
    op.drop_index('ix_training_runs_id', table_name='training_runs')
    op.drop_table('training_runs')

    op.create_table(
        'training_runs',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('model_name', sa.String(), nullable=False),
        sa.Column('metrics', sa.JSON(), nullable=False),
        sa.Column('artifact_path', sa.String(), nullable=False),
        sa.Column('created_at', sa.DateTime(), nullable=True),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_training_runs_id', 'training_runs', ['id'])

    op.drop_index('ix_training_jobs_job_id', table_name='training_jobs')
    op.drop_index('ix_training_jobs_id', table_name='training_jobs')
    op.drop_table('training_jobs')

    op.drop_index('ix_customer_data_customer_id', table_name='customer_data')
    op.drop_index('ix_customer_data_id', table_name='customer_data')
    op.drop_table('customer_data')
