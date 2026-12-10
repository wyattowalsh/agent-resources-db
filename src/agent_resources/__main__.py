"""CLI entrypoint: `python -m agent_resources` or `agent-resources`."""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from ._version import __version__
from .chartdb import export_schema_artifacts
from .clients import (
    DB_PATH,
    KAGGLE_DATASET_SLUG,
    WORK_DIR,
    _sync_kaggle_dataset_metadata,
    resolve_kaggle_credentials,
)
from .models import PipelineConfig
from .pipeline import run_pipeline
from .plugins import list_metrics, list_sources, list_taxonomy_rules, load_external_plugins


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run or inspect the Agent Resources Medallion Lakehouse pipeline.")
    parser.add_argument("--version", action="version", version=f"agent-resources-db {__version__}")
    parser.add_argument("--list-plugins", action="store_true", help="Print registered sources, Gold metrics, and taxonomy rules as JSON and exit")
    parser.add_argument("--skip-github", action="store_true", help="Skip GitHub topic discovery & pruning")
    parser.add_argument("--skip-registries", action="store_true", help="Skip external MCP/skills registries")
    parser.add_argument("--backfill-n", type=int, default=250, help="Max gap repos to backfill via Core API")
    parser.add_argument("--readme-n", type=int, default=150, help="Max top repos to cache README markdown")
    parser.add_argument("--force", action="store_true", help="Ignore TTL cache and force refetch")
    parser.add_argument("--only-sources", type=str, default="", help="Comma-separated allowlist of source plugins to run")
    parser.add_argument("--publish-kaggle", action="store_true", help="Publish exported artifacts to Kaggle Dataset via kagglehub")
    parser.add_argument("--sync-kaggle-meta", action="store_true", help="Sync WORK_DIR/dataset-metadata.json & cover image to Kaggle Dataset without re-running ingestion")
    parser.add_argument("--kaggle-slug", type=str, default=KAGGLE_DATASET_SLUG, help="Target Kaggle Dataset slug (<owner>/<dataset>)")
    parser.add_argument("--dry-run", action="store_true", help="Run pipeline without publishing to Kaggle and print DQ summary")
    parser.add_argument("--export-schema", "--export-chartdb", dest="export_schema", action="store_true", help="Export ChartDB JSON, tbls/Liam ERD JSON, and DBML 2.0 schema artifacts from DB_PATH and exit")
    parser.add_argument(
        "--discover",
        choices=("all", "gems", "rising", "champions", "mcp"),
        default=None,
        help="Query advanced discovery SQL views (v_hidden_gems, v_rising_stars, v_category_champions, v_mcp_powerhouses) from DB_PATH as JSON and exit",
    )
    parser.add_argument("--limit", type=int, default=15, help="Max rows per view when using --discover (default: 15)")
    args = parser.parse_args(argv)

    if args.sync_kaggle_meta:
        has_creds = resolve_kaggle_credentials()
        synced = _sync_kaggle_dataset_metadata(args.kaggle_slug, WORK_DIR) if has_creds else False
        print(
            json.dumps(
                {
                    "dataset_slug": args.kaggle_slug,
                    "dataset_url": f"https://www.kaggle.com/datasets/{args.kaggle_slug}",
                    "credentials_found": has_creds,
                    "metadata_synced": synced,
                },
                indent=2,
            )
        )
        return 0 if synced else 1

    if args.discover:
        import sqlite3

        if not DB_PATH.exists():
            print(f"Database not found at {DB_PATH}. Run the pipeline first.", file=sys.stderr)
            return 2

        view_map = {
            "gems": "v_hidden_gems",
            "rising": "v_rising_stars",
            "champions": "v_category_champions",
            "mcp": "v_mcp_powerhouses",
        }
        selected = list(view_map.items()) if args.discover == "all" else [(args.discover, view_map[args.discover])]
        out_views: dict[str, list[dict[str, object]]] = {}
        with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as conn:
            conn.row_factory = sqlite3.Row
            for _key, vname in selected:
                rows = conn.execute(f"SELECT * FROM {vname} LIMIT ?", (max(1, args.limit),)).fetchall()
                out_views[vname] = [dict(r) for r in rows]
        print(json.dumps(out_views, indent=2))
        return 0

    if args.export_schema:
        out = export_schema_artifacts(db_path=DB_PATH, work_dir=WORK_DIR)
        c_schema = out["chartdb_schema"]
        t_schema = out["tbls_schema"]
        print(
            json.dumps(
                {
                    "chartdb_json": str(out["chartdb_json"]),
                    "tbls_json": str(out["tbls_json"]),
                    "dbml": str(out["dbml"]),
                    "tables": len(c_schema["tables"]),
                    "views": len(c_schema["views"]),
                    "foreign_keys": len(c_schema["fk_info"]),
                    "virtual_relations": sum(1 for r in t_schema["relations"] if r.get("virtual")),
                },
                indent=2,
            )
        )
        return 0

    if args.list_plugins:
        load_external_plugins()
        payload = {
            "package_version": __version__,
            "sources": [s.model_dump() for s in list_sources()],
            "metrics": [m.model_dump() for m in list_metrics()],
            "taxonomy_rules": [r.model_dump() for r in list_taxonomy_rules()],
        }
        print(json.dumps(payload, indent=2))
        return 0

    only_sources = [s.strip() for s in args.only_sources.split(",") if s.strip()] or None
    cfg = PipelineConfig(
        skip_github=args.skip_github,
        skip_registries=args.skip_registries,
        backfill_top_n=args.backfill_n,
        readme_top_n=args.readme_n,
        force_refetch=args.force,
        only_sources=only_sources,
        publish_kaggle_dataset=args.publish_kaggle and not args.dry_run,
        kaggle_dataset_slug=args.kaggle_slug,
    )
    gold_df, stage_errors = run_pipeline(cfg)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "gold_repos": int(gold_df.height), "stage_errors": stage_errors}, indent=2))
    return 1 if stage_errors else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
