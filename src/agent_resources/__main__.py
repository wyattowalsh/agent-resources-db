"""CLI entrypoint: `python -m agent_resources` or `agent-resources`."""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from ._version import __version__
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
    parser.add_argument("--publish-kaggle", action="store_true", help="Publish exported artifacts to Kaggle Dataset via kagglehub")
    args = parser.parse_args(argv)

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

    cfg = PipelineConfig(
        skip_github=args.skip_github,
        skip_registries=args.skip_registries,
        backfill_top_n=args.backfill_n,
        readme_top_n=args.readme_n,
        force_refetch=args.force,
        publish_kaggle_dataset=args.publish_kaggle,
    )
    _gold_df, stage_errors = run_pipeline(cfg)
    return 1 if stage_errors else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
