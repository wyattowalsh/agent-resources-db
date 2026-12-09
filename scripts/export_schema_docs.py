"""Deterministically regenerate committed docs/schema/ artifacts (DBML 2.0, ChartDB JSON, tbls/Liam ERD JSON)."""
from __future__ import annotations

import tempfile
from pathlib import Path

import agent_resources.clients as clients_mod
import agent_resources.models as models_mod
from agent_resources.chartdb import export_schema_artifacts


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    docs_schema_dir = repo_root / "docs" / "schema"
    docs_schema_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="agent_resources_schema_") as tmp:
        tmp_path = Path(tmp)
        db_path = tmp_path / "agent_resources_medallion.db"
        alembic_dir = tmp_path / "alembic"

        clients_mod.WORK_DIR = tmp_path
        clients_mod.ALEMBIC_DIR = alembic_dir
        clients_mod.DB_PATH = db_path
        models_mod.ALEMBIC_DIR = alembic_dir
        models_mod.DB_PATH = db_path
        models_mod.engine = models_mod.create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
        models_mod.init_and_upgrade_alembic()
        models_mod.engine.dispose()

        out = export_schema_artifacts(
            db_path=db_path,
            work_dir=docs_schema_dir,
            write_canonical_tbls_name=True,
        )
        print(
            f"Exported schema docs to {docs_schema_dir}: "
            f"{out['tbls_json'].name}, {out['chartdb_json'].name}, {out['dbml'].name} "
            f"({len(out['chartdb_schema']['tables'])} tables, {len(out['chartdb_schema']['views'])} views, "
            f"{len(out['tbls_schema']['relations'])} relations)."
        )


if __name__ == "__main__":
    main()
