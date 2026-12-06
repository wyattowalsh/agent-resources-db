"""Medallion SQLModel schema (Bronze / Silver / Gold), Alembic setup, TTL cache, and safe SQLite export."""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from urllib.parse import urlparse

from alembic import command
from alembic.config import Config as AlembicConfig
from sqlalchemy import event, inspect, text
from sqlmodel import Field, Session, SQLModel, create_engine, select

from .clients import ALEMBIC_DIR, DB_PATH, ensure_utc, logger, payload_sha256, utcnow

DB_URL = f"sqlite:///{DB_PATH}"
engine = create_engine(DB_URL, echo=False)


@event.listens_for(engine, "connect")
def _set_sqlite_pragmas(dbapi_conn, _conn_record):
    cur = dbapi_conn.cursor()
    cur.execute("PRAGMA journal_mode=WAL;")
    cur.execute("PRAGMA synchronous=NORMAL;")
    cur.execute("PRAGMA foreign_keys=ON;")
    cur.close()


# --- BRONZE LAYER ---
class BronzeSourcePayload(SQLModel, table=True):
    __tablename__ = "bronze_source_payload"
    source: str = Field(primary_key=True)
    external_id: str = Field(primary_key=True)
    endpoint: str = ""
    payload_hash: str = Field(default="", index=True)
    raw_json: str = "{}"
    fetched_at: datetime = Field(default_factory=utcnow)


class BronzeFetchLog(SQLModel, table=True):
    __tablename__ = "bronze_fetch_log"
    cache_key: str = Field(primary_key=True)
    source: str = Field(default="", index=True)
    endpoint: str = ""
    http_status: int = 200
    item_count: int = 0
    incomplete_results: bool = False
    next_cursor: str = ""
    etag: str = ""
    fetched_at: datetime = Field(default_factory=utcnow)


class BronzePipelineRun(SQLModel, table=True):
    """Execution telemetry for unattended scheduled Kaggle runs."""
    __tablename__ = "bronze_pipeline_run"
    run_id: str = Field(primary_key=True)
    runtime: str = ""
    started_at: datetime = Field(default_factory=utcnow)
    finished_at: datetime | None = None
    duration_s: float = 0.0
    status: str = "running"  # running | success | partial | failed
    repos_total: int = 0
    listings_total: int = 0
    topics_approved: int = 0
    readmes_cached: int = 0
    dq_passed: bool = False
    notes_json: str = "{}"


# --- SILVER LAYER ---
class SilverTopic(SQLModel, table=True):
    __tablename__ = "silver_topic"
    name: str = Field(primary_key=True)
    display_name: str = ""
    featured: bool = False
    curated: bool = False
    search_score: float = 0.0
    description: str = ""
    matched_query: str = ""
    cooccurrence_count: int = 0
    seed_breadth: int = 0
    median_stars: float = 0.0
    total_log_stars: float = 0.0
    recent_repo_share: float = 0.0
    repo_count: int | None = None
    smoothed_precision: float | None = None
    log_lift: float | None = None
    sample_agent_precision: float | None = None
    lexicon_match: bool = False
    signal_score: float = 0.0
    status: str = Field(default="candidate", index=True)
    prune_reason: str = ""
    updated_at: datetime = Field(default_factory=utcnow)


class SilverRepo(SQLModel, table=True):
    __tablename__ = "silver_repo"
    id: int = Field(primary_key=True)
    full_name: str = Field(index=True)
    full_name_lower: str = Field(index=True, unique=True)
    description: str = ""
    stars: int = Field(default=0, index=True)
    forks: int = 0
    open_issues: int = 0
    language: str = ""
    license_spdx: str = ""
    homepage: str = ""
    url: str = ""
    is_archived: bool = False
    is_fork: bool = False
    created_at: str = ""
    pushed_at: str = ""
    topics_json: str = "[]"
    discovery_source: str = Field(default="github_topic", index=True)
    updated_at: datetime = Field(default_factory=utcnow)


class SilverRepoReadme(SQLModel, table=True):
    __tablename__ = "silver_repo_readme"
    repo_id: int = Field(primary_key=True, foreign_key="silver_repo.id")
    readme_sha: str = ""
    readme_chars: int = 0
    readme_text: str = ""
    fetched_at: datetime = Field(default_factory=utcnow)


class SilverRepoTopic(SQLModel, table=True):
    __tablename__ = "silver_repo_topic"
    repo_id: int = Field(primary_key=True, foreign_key="silver_repo.id")
    topic_name: str = Field(primary_key=True, foreign_key="silver_topic.name")
    source: str = Field(primary_key=True)


class SilverRegistryListing(SQLModel, table=True):
    __tablename__ = "silver_registry_listing"
    source: str = Field(primary_key=True)
    external_id: str = Field(primary_key=True)
    listing_type: str = Field(default="mcp_server", index=True)
    name: str = Field(default="", index=True)
    title: str = ""
    version: str = ""
    description: str = ""
    canonical_url: str = ""
    repo_url: str = ""
    github_full_name_lower: str = Field(default="", index=True)
    repo_subpath: str = ""
    package_registry: str = ""
    package_name: str = ""
    downloads: int = 0
    registry_stars: int = 0
    tools_count: int = 0
    remotes_count: int = 0
    is_official: bool = Field(default=False, index=True)
    is_deprecated: bool = False
    attributes_json: str = "[]"
    updated_at: datetime = Field(default_factory=utcnow)


# --- GOLD LAYER ---
class GoldAgentRepoMart(SQLModel, table=True):
    __tablename__ = "gold_agent_repo_mart"
    repo_id: int = Field(primary_key=True, foreign_key="silver_repo.id")
    full_name: str = Field(index=True)
    primary_category: str = Field(default="general-ai-agent", index=True)
    categories_json: str = "[]"
    stars: int = Field(default=0, index=True)
    stars_per_day: float = 0.0
    fork_ratio: float = 0.0
    age_days: float = -1.0
    days_since_push: float = -1.0
    is_active_90d: bool = Field(default=False, index=True)
    language: str = ""
    license_spdx: str = ""
    has_license: bool = False
    has_readme: bool = False
    readme_chars: int = 0
    registry_source_count: int = Field(default=0, index=True)
    has_official_listing: bool = Field(default=False, index=True)
    total_listings: int = 0
    total_downloads: int = 0
    total_tools: int = 0
    total_remotes: int = 0
    sources_json: str = "[]"
    glama_urls_json: str = "[]"
    ecosystem_score: float = Field(default=0.0, index=True)
    discovery_source: str = ""
    built_at: datetime = Field(default_factory=utcnow)


def init_and_upgrade_alembic() -> AlembicConfig:
    versions_dir = ALEMBIC_DIR / "versions"
    versions_dir.mkdir(parents=True, exist_ok=True)
    ini_path = ALEMBIC_DIR / "alembic.ini"
    ini_path.write_text(f"[alembic]\nscript_location = {ALEMBIC_DIR}\nsqlalchemy.url = {DB_URL}\n", encoding="utf-8")

    (ALEMBIC_DIR / "script.py.mako").write_text(
        '"""${message}\n\nRevision ID: ${up_revision}\nRevises: ${down_revision | comma,n}\n"""\n'
        "from alembic import op\nimport sqlalchemy as sa\nimport sqlmodel\n\n"
        "revision = ${repr(up_revision)}\n"
        "down_revision = ${repr(down_revision)}\n"
        "branch_labels = ${repr(branch_labels)}\n"
        "depends_on = ${repr(depends_on)}\n\n"
        "def upgrade() -> None:\n    ${upgrades if upgrades else 'pass'}\n\n"
        "def downgrade() -> None:\n    ${downgrades if downgrades else 'pass'}\n",
        encoding="utf-8",
    )
    (ALEMBIC_DIR / "env.py").write_text(
        "from alembic import context\n"
        "from sqlalchemy import engine_from_config, pool\n"
        "from sqlmodel import SQLModel\n\n"
        "config = context.config\n"
        "target_metadata = SQLModel.metadata\n\n"
        "def run_migrations_online() -> None:\n"
        "    connectable = engine_from_config(config.get_section(config.config_ini_section, {}), prefix='sqlalchemy.', poolclass=pool.NullPool)\n"
        "    with connectable.connect() as connection:\n"
        "        context.configure(connection=connection, target_metadata=target_metadata, render_as_batch=True)\n"
        "        with context.begin_transaction():\n"
        "            context.run_migrations()\n\n"
        "run_migrations_online()\n",
        encoding="utf-8",
    )

    cfg = AlembicConfig(str(ini_path))
    cfg.set_main_option("script_location", str(ALEMBIC_DIR))
    cfg.set_main_option("sqlalchemy.url", DB_URL)

    # Deterministic baseline revision ID: autogenerates the exact diff against any mounted
    # prior DB (emitting ONLY missing tables/columns) and ALWAYS executes `upgrade head`
    # via SQLite batch mode so newly added columns migrate seamlessly on Run 2+.
    baseline_rev = "0001_medallion"
    if not list(versions_dir.glob(f"{baseline_rev}_*.py")):
        if inspect(engine).has_table("alembic_version"):
            with engine.begin() as conn:
                conn.execute(text("DELETE FROM alembic_version;"))
        command.revision(
            cfg,
            rev_id=baseline_rev,
            message="sync_medallion_bronze_silver_gold",
            autogenerate=True,
        )
    command.upgrade(cfg, "head")
    SQLModel.metadata.create_all(engine)
    create_analytical_views()
    logger.success(f"Alembic upgraded to head ({baseline_rev}) on {DB_PATH.name} -> {sorted(inspect(engine).get_table_names())}")
    return cfg


def create_analytical_views() -> None:
    """Create composite indexes and refresh 6 ready-to-query SQL views (DROP+CREATE prevents stale schemas)."""
    indexes = [
        "CREATE INDEX IF NOT EXISTS ix_reg_src_repo ON silver_registry_listing (source, github_full_name_lower);",
        "CREATE INDEX IF NOT EXISTS ix_gold_cat_score ON gold_agent_repo_mart (primary_category, ecosystem_score DESC);",
    ]
    views = {
        "v_top_agent_repos": """
            SELECT full_name, primary_category, stars, stars_per_day, fork_ratio, days_since_push,
                   is_active_90d, language, license_spdx, registry_source_count, has_official_listing,
                   total_downloads, has_readme, ecosystem_score, discovery_source
            FROM gold_agent_repo_mart
            ORDER BY ecosystem_score DESC, stars DESC""",
        "v_trending_repos": """
            SELECT full_name, primary_category, stars, stars_per_day, fork_ratio, age_days,
                   days_since_push, language, registry_source_count, has_official_listing, ecosystem_score
            FROM gold_agent_repo_mart
            WHERE is_active_90d = 1 AND stars >= 50
            ORDER BY stars_per_day DESC, stars DESC""",
        "v_category_summary": """
            SELECT primary_category,
                   COUNT(*) AS repo_count,
                   SUM(CASE WHEN has_official_listing THEN 1 ELSE 0 END) AS official_repos,
                   SUM(CASE WHEN is_active_90d THEN 1 ELSE 0 END) AS active_90d_repos,
                   ROUND(AVG(stars), 1) AS avg_stars,
                   MAX(stars) AS max_stars,
                   SUM(total_downloads) AS total_downloads
            FROM gold_agent_repo_mart
            GROUP BY primary_category
            ORDER BY repo_count DESC""",
        "v_source_coverage": """
            SELECT source, listing_type,
                   COUNT(*) AS listings,
                   COUNT(DISTINCT CASE WHEN github_full_name_lower != '' THEN github_full_name_lower END) AS unique_github_repos,
                   SUM(CASE WHEN is_official THEN 1 ELSE 0 END) AS official_listings,
                   SUM(downloads) AS total_downloads
            FROM silver_registry_listing
            GROUP BY source, listing_type
            ORDER BY listings DESC""",
        "v_glama_attribution": """
            SELECT g.full_name, g.stars, g.primary_category, g.glama_urls_json
            FROM gold_agent_repo_mart g
            WHERE g.glama_urls_json != '[]'
            ORDER BY g.stars DESC""",
        "v_repos_with_readmes": """
            SELECT g.repo_id, g.full_name, g.primary_category, g.stars, g.ecosystem_score,
                   r.readme_chars, r.readme_text
            FROM gold_agent_repo_mart g
            INNER JOIN silver_repo_readme r ON g.repo_id = r.repo_id
            ORDER BY g.ecosystem_score DESC""",
    }
    with engine.begin() as conn:
        for stmt in indexes:
            conn.execute(text(stmt))
        for name, query in views.items():
            conn.execute(text(f"DROP VIEW IF EXISTS {name};"))
            conn.execute(text(f"CREATE VIEW {name} AS {query};"))


def finalize_sqlite_for_export() -> None:
    """Checkpoint WAL, switch to DELETE journal mode, VACUUM, and dispose pool so .db is 100% self-contained."""
    with engine.connect() as conn:
        conn.execute(text("PRAGMA wal_checkpoint(TRUNCATE);"))
        conn.execute(text("PRAGMA journal_mode=DELETE;"))
        conn.execute(text("VACUUM;"))
    engine.dispose()
    logger.success(f"SQLite checkpointed & vacuumed for safe artifact export ({DB_PATH.name})")


def is_cache_fresh(session: Session, cache_key: str, ttl_hours: float = 24.0) -> bool:
    """TTL-aware resumability: skips recently fetched keys, refreshes expired ones on scheduled cron runs."""
    log = session.get(BronzeFetchLog, cache_key)
    if log is None or log.fetched_at is None:
        return False
    fetched = ensure_utc(log.fetched_at)
    return (utcnow() - fetched) < timedelta(hours=ttl_hours)


_GH_RESERVED_OWNERS = {
    "topics", "sponsors", "explore", "marketplace", "orgs", "users",
    "features", "settings", "collections", "events", "trending", "search",
}
_GH_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,99}$")


def parse_github_repo_url(url: str | None) -> tuple[str, str]:
    if not url:
        return "", ""
    raw = url.strip()
    if raw.startswith("git+"):
        raw = raw[4:]
    if raw.startswith("git@github.com:"):
        raw = "https://github.com/" + raw[len("git@github.com:"):]
    elif raw.startswith("git://github.com/"):
        raw = "https://github.com/" + raw[len("git://github.com/"):]
    elif raw.startswith(("github.com/", "www.github.com/")):
        raw = "https://" + raw
    try:
        parsed = urlparse(raw)
    except Exception:
        return "", ""
    if (parsed.netloc or "").lower().removeprefix("www.") != "github.com":
        return "", ""
    parts = [p for p in parsed.path.strip("/").split("/") if p]
    if len(parts) < 2:
        return "", ""
    owner = parts[0].lower()
    repo = parts[1].lower().removesuffix(".git")
    if owner in _GH_RESERVED_OWNERS or not _GH_SLUG_RE.match(owner) or not _GH_SLUG_RE.match(repo):
        return "", ""
    subpath = "/".join(parts[4:]) if (len(parts) >= 5 and parts[2] in ("tree", "blob")) else ""
    return f"{owner}/{repo}", subpath


def upsert_bronze(session: Session, source: str, external_id: str, endpoint: str, payload) -> bool:
    raw_str = json.dumps(payload, ensure_ascii=False, default=str) if not isinstance(payload, str) else payload
    h = payload_sha256(raw_str)
    existing = session.get(BronzeSourcePayload, (source, external_id))
    if existing is not None and existing.payload_hash == h:
        return False
    session.merge(
        BronzeSourcePayload(
            source=source, external_id=external_id, endpoint=endpoint,
            payload_hash=h, raw_json=raw_str, fetched_at=utcnow(),
        )
    )
    return True


def upsert_silver_repo(session: Session, raw: dict, discovery_source: str = "github_topic") -> int:
    repo_id = int(raw["id"])
    full_name = raw["full_name"]
    full_lower = full_name.lower()
    lic = raw.get("license") or {}
    topics = raw.get("topics") or []

    existing = session.get(SilverRepo, repo_id)
    if existing is None:
        # Handle GitHub rename/transfer collision on unique full_name_lower safely
        collision = session.exec(select(SilverRepo).where(SilverRepo.full_name_lower == full_lower)).first()
        if collision is not None:
            collision.full_name_lower = f"{collision.full_name_lower}#stale_{collision.id}"
            session.flush()
        session.add(
            SilverRepo(
                id=repo_id, full_name=full_name, full_name_lower=full_lower,
                description=(raw.get("description") or "")[:1000],
                stars=int(raw.get("stargazers_count", 0)),
                forks=int(raw.get("forks_count", 0)),
                open_issues=int(raw.get("open_issues_count", 0)),
                language=raw.get("language") or "",
                license_spdx=lic.get("spdx_id") or "",
                homepage=raw.get("homepage") or "",
                url=raw.get("html_url") or "",
                is_archived=bool(raw.get("archived", False)),
                is_fork=bool(raw.get("fork", False)),
                created_at=raw.get("created_at") or "",
                pushed_at=raw.get("pushed_at") or "",
                topics_json=json.dumps(topics),
                discovery_source=discovery_source,
            )
        )
    else:
        existing.full_name = full_name
        existing.full_name_lower = full_lower
        existing.description = (raw.get("description") or existing.description)[:1000]
        existing.stars = int(raw.get("stargazers_count", existing.stars))
        existing.forks = int(raw.get("forks_count", existing.forks))
        existing.open_issues = int(raw.get("open_issues_count", existing.open_issues))
        existing.language = raw.get("language") or existing.language
        existing.license_spdx = lic.get("spdx_id") or existing.license_spdx
        existing.homepage = raw.get("homepage") or existing.homepage
        existing.is_archived = bool(raw.get("archived", existing.is_archived))
        existing.pushed_at = raw.get("pushed_at") or existing.pushed_at
        existing.topics_json = json.dumps(topics)
        existing.updated_at = utcnow()
    return repo_id
