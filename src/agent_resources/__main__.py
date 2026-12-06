"""CLI entrypoint: `python -m agent_resources`."""
from __future__ import annotations

import argparse

from .clients import utcnow
from .github_ingest import run_backfill_and_readmes, run_github_discovery_and_pruning
from .gold import build_gold_marts, run_stage
from .models import init_and_upgrade_alembic
from .registry_ingest import run_directories_and_skills, run_mcp_registries


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Agent Resources Medallion Lakehouse pipeline.")
    parser.add_argument("--skip-github", action="store_true", help="Skip GitHub topic discovery & pruning")
    parser.add_argument("--skip-registries", action="store_true", help="Skip external MCP/skills registries")
    parser.add_argument("--backfill-n", type=int, default=250, help="Max gap repos to backfill via Core API")
    parser.add_argument("--readme-n", type=int, default=150, help="Max top repos to cache README markdown")
    parser.add_argument("--force", action="store_true", help="Ignore TTL cache and force refetch")
    args = parser.parse_args()

    started = utcnow()
    stage_errors: dict[str, str] = {}
    init_and_upgrade_alembic()
    if not args.skip_github:
        run_stage("github_discovery_pruning", run_github_discovery_and_pruning, stage_errors, force_refetch=args.force)
    if not args.skip_registries:
        run_stage("mcp_registries", run_mcp_registries, stage_errors, reset_cursors=args.force)
        run_stage("directories_and_skills", run_directories_and_skills, stage_errors, force_refetch=args.force)
    run_stage("backfill_and_readmes", run_backfill_and_readmes, stage_errors, backfill_top_n=args.backfill_n, readme_top_n=args.readme_n)
    build_gold_marts(run_started_at=started, stage_errors=stage_errors)


if __name__ == "__main__":
    main()
