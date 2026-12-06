"""CLI entrypoint: `python -m agent_resources` or `agent-resources`."""
from __future__ import annotations

import argparse

from .models import PipelineConfig
from .pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Agent Resources Medallion Lakehouse pipeline.")
    parser.add_argument("--skip-github", action="store_true", help="Skip GitHub topic discovery & pruning")
    parser.add_argument("--skip-registries", action="store_true", help="Skip external MCP/skills registries")
    parser.add_argument("--backfill-n", type=int, default=250, help="Max gap repos to backfill via Core API")
    parser.add_argument("--readme-n", type=int, default=150, help="Max top repos to cache README markdown")
    parser.add_argument("--force", action="store_true", help="Ignore TTL cache and force refetch")
    args = parser.parse_args()

    cfg = PipelineConfig(
        skip_github=args.skip_github,
        skip_registries=args.skip_registries,
        backfill_top_n=args.backfill_n,
        readme_top_n=args.readme_n,
        force_refetch=args.force,
    )
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
