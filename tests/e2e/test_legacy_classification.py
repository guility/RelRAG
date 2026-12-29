"""An upgrade from the published schema must not broaden existing READ grants."""

import os
from pathlib import Path
from runpy import run_path
from uuid import uuid4

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import create_engine

pytestmark = pytest.mark.e2e


def test_existing_indexes_are_private_and_keep_their_grants():
    dsn = os.getenv("RELRAG_TEST_PG_DSN")
    if not dsn:
        pytest.skip("requires an isolated pgvector test database")
    engine = create_engine(dsn.replace("postgresql://", "postgresql+psycopg://", 1))
    directory = Path(__file__).resolve().parents[2] / "alembic" / "versions"

    def migrate(version):
        run_path(str(next(directory.glob(f"{version}_*.py"))))["upgrade"]()

    try:
        with engine.connect() as conn, Operations.context(MigrationContext.configure(conn)):
            # DDL, test objects and local search_path roll back on connection close.
            schema = "legacy_" + uuid4().hex
            conn.exec_driver_sql(f"CREATE SCHEMA {schema}")
            conn.exec_driver_sql(f"SET LOCAL search_path TO {schema}, public")
            migrate("001")
            migrate("002")
            config, index, role = uuid4(), uuid4(), uuid4()
            conn.exec_driver_sql(
                "INSERT INTO configuration(id,chunking_strategy,embedding_model,embedding_dimensions,"
                "chunk_size,chunk_overlap) VALUES (%s,'recursive','test',1024,512,0)", (config,)
            )
            conn.exec_driver_sql(
                "INSERT INTO collection(id,configuration_id,created_at,updated_at) VALUES (%s,%s,now(),now())",
                (index, config),
            )
            conn.exec_driver_sql("INSERT INTO role(id,name) VALUES (%s,'legacy')", (role,))
            conn.exec_driver_sql(
                """INSERT INTO permission(id,collection_id,subject,role_id,actions_override,created_at)
                   VALUES (%s,%s,'reader',%s,'["read"]',now())""", (uuid4(), index, role)
            )
            migrate("003")
            assert conn.exec_driver_sql("SELECT classification FROM collection").scalar_one() == "confidential"
            assert conn.exec_driver_sql("SELECT subject,actions_override FROM permission").one() == ("reader", ["read"])
    finally:
        engine.dispose()
