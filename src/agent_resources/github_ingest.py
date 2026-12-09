"""GitHub topic discovery, 4-stage pruning funnel, repo harvest, gap backfill, and README cache."""
from __future__ import annotations

import re
import time
from datetime import timedelta

import httpx
import numpy as np
import polars as pl
from sqlmodel import Session, col, select
from tqdm.auto import tqdm

from .clients import (
    GH_HEADERS,
    AdaptiveRateController,
    async_http2_map,
    ensure_utc,
    gh_get,
    logger,
    payload_sha256,
    run_async,
    utcnow,
)
from .models import (
    BronzeFetchLog,
    SilverRegistryListing,
    SilverRepo,
    SilverRepoReadme,
    SilverRepoTopic,
    SilverTopic,
    engine,
    is_cache_fresh,
    upsert_silver_repo,
)

SEED_QUERIES = [
    "ai-agent", "agent-skill", "agent-plugin", "agent-harness", "agent-memory",
    "agent-framework", "agent-orchestration", "mcp", "model-context-protocol",
    "a2a", "claude-code", "coding-agent", "computer-use", "browser-agent",
]
SEED_TOPICS = [
    "ai-agents", "agent-skills", "agent-plugins", "agent-harness", "harness-engineering",
    "mcp", "mcp-server", "a2a-protocol", "claude-code", "claude-skills",
    "claude-code-plugin", "coding-agents", "computer-use", "browser-agent", "agent-memory",
]

EXCLUDED_TOPICS = {
    "python", "python3", "typescript", "javascript", "nodejs", "rust", "go", "golang",
    "java", "kotlin", "swift", "cpp", "c", "csharp", "ruby", "php", "elixir", "shell",
    "bash", "html", "css", "sql", "wasm", "webassembly",
    "open-source", "opensource", "self-hosted", "local-first", "cli", "api", "sdk",
    "framework", "library", "boilerplate", "template", "starter", "docker", "kubernetes",
    "linux", "macos", "windows", "web", "frontend", "backend", "fullstack", "devtools",
    "developer-tools", "productivity", "automation", "workflow", "workflow-automation",
    "awesome", "awesome-list", "awesome-lists", "awesome-resources", "tutorial", "tutorials",
    "documentation", "react", "nextjs", "vue", "svelte", "electron", "fastapi", "flask",
    "django", "sqlite", "postgresql", "redis", "mongodb", "playwright", "puppeteer",
    "web-scraping", "chrome", "chrome-extension", "vscode", "vscode-extension", "obsidian",
    "telegram", "telegram-bot", "discord", "discord-bot", "slack", "whatsapp", "bot",
    "ai", "artificial-intelligence", "machine-learning", "deep-learning", "ml", "nlp",
    "data-science", "llm", "llms", "large-language-models", "generative-ai", "genai",
    "openai", "anthropic", "claude", "gemini", "chatgpt", "gpt", "ollama", "deepseek",
    "qwen", "llama", "mistral", "huggingface", "rag", "retrieval-augmented-generation",
    "vector-database", "embeddings", "prompt-engineering", "chatbot", "multimodal",
    "vision", "ocr", "voice", "tts", "stt", "mlops", "llmops", "vibe-coding",
}

CORE_ALLOWLIST = {
    "ai-agents", "ai-agent", "agentic-ai", "autonomous-agents", "multi-agent",
    "multi-agent-systems", "llm-agents", "agent-skills", "agent-plugins",
    "agent-harness", "harness-engineering", "agent-framework", "agent-memory",
    "agent-orchestration", "mcp", "model-context-protocol", "mcp-server", "mcp-client",
    "a2a", "a2a-protocol", "agent2agent", "claude-code", "claude-skills",
    "claude-code-skills", "claude-code-plugin", "claude-code-plugins", "codex-skills",
    "codex-plugin", "cursor-rules", "cursor-skills", "gemini-cli-skills",
    "coding-agents", "coding-agent", "ai-coding-agent", "computer-use",
    "computer-use-agent", "browser-agent", "browser-use", "subagents",
    "context-engineering", "agentic-rag", "openclaw", "openclaw-skills",
    "claude-agent-sdk", "skill-md",
}

AGENT_LEXICON_RE = re.compile(
    r"(agent|skill|plugin|harness|mcp|model-context-protocol|a2a|agent2agent|"
    r"subagent|tool-use|function-call|computer-use|browser-use|gui-agent|"
    r"claude-code|codex|cursor-rules|cursor-skills|openclaw|opencode|hermes|"
    r"gemini-cli|context-eng|orchestr|long-horizon|spec-driven|loop-eng|"
    r"guardrail|agentic|cowork|pi-coding)",
    re.IGNORECASE,
)


def minmax(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr
    span = arr.max() - arr.min()
    return np.zeros_like(arr) if span == 0 else (arr - arr.min()) / span


def robust_minmax(arr: np.ndarray, low_q: float = 0.01, high_q: float = 0.99) -> np.ndarray:
    """Winsorized [low_q, high_q] min-max scaling preventing extreme mega-outliers from compressing [0, 1] scores."""
    if arr.size < 10:
        return minmax(arr)
    lo, hi = float(np.quantile(arr, low_q)), float(np.quantile(arr, high_q))
    if hi <= lo:
        return minmax(arr)
    clipped = np.clip(arr, lo, hi)
    return (clipped - lo) / (hi - lo)


def wilson_lower_bound(successes: int, n: int, z: float = 1.645) -> float:
    """One-sided Wilson score lower confidence bound (default z=1.645 ~ 95% one-sided / 90% two-sided)."""
    if n <= 0 or successes <= 0:
        return 0.0
    p = min(max(successes / n, 0.0), 1.0)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = p + z2 / (2.0 * n)
    margin = z * float(np.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n))
    return round(max(0.0, (center - margin) / denom), 4)


def compute_adaptive_topic_bounds(repo_counts: list[int], precisions: list[float]) -> tuple[int, int, float]:
    """Derive statistically grounded topic pruning bounds (floor, log-Tukey upper fence, Q25 precision floor)."""
    valid_counts = np.asarray([c for c in repo_counts if c > 0], dtype=np.float64)
    if valid_counts.size >= 8:
        min_repos = int(np.clip(np.quantile(valid_counts, 0.05), 10, 50))
        log_c = np.log1p(valid_counts)
        q25, q75 = float(np.quantile(log_c, 0.25)), float(np.quantile(log_c, 0.75))
        iqr = max(q75 - q25, 0.5)
        max_repos = int(np.clip(np.expm1(q75 + 1.5 * iqr), 25_000, 150_000))
    else:
        min_repos, max_repos = 15, 60_000

    valid_precs = np.asarray([p for p in precisions if p > 0.0], dtype=np.float64)
    min_prec = float(np.clip(np.quantile(valid_precs, 0.25), 0.005, 0.02)) if valid_precs.size >= 8 else 0.008
    return min_repos, max_repos, round(min_prec, 5)


def get_github_delays() -> tuple[float, float]:
    rl = gh_get("/rate_limit")["resources"]
    search_delay = 62.0 / max(rl["search"]["limit"], 1)
    core_delay = 0.25 if rl["core"]["limit"] >= 1000 else 1.5
    logger.info(
        f"GitHub Search={rl['search']['remaining']}/{rl['search']['limit']} ({search_delay:.2f}s) | "
        f"Core={rl['core']['remaining']}/{rl['core']['limit']} ({core_delay:.2f}s)"
    )
    return search_delay, core_delay


def run_github_discovery_and_pruning(
    pages_per_seed: int = 2,
    top_candidates: int = 80,
    harvest_top_k: int = 25,
    min_stars: int = 25,
    ttl_hours: float = 168.0,
    force_refetch: bool = False,
) -> None:
    search_delay, _ = get_github_delays()

    with Session(engine) as session:
        known_topics = set(session.exec(select(SilverTopic.name)).all())

        for q in tqdm(SEED_QUERIES, desc="GitHub /search/topics"):
            for page in range(1, pages_per_seed + 1):
                ckey = f"gh:topics:{q}:p{page}"
                if not force_refetch and is_cache_fresh(session, ckey, ttl_hours=ttl_hours):
                    continue
                data = gh_get("/search/topics", params={"q": q, "per_page": 100, "page": page})
                items = data.get("items", [])
                for item in items:
                    name = item["name"].strip().lower()
                    score = float(item.get("score") or 0.0)
                    ex = session.get(SilverTopic, name)
                    if ex is None:
                        session.add(
                            SilverTopic(
                                name=name,
                                display_name=item.get("display_name") or "",
                                featured=bool(item.get("featured", False)),
                                curated=bool(item.get("curated", False)),
                                search_score=score,
                                description=item.get("short_description") or "",
                                matched_query=q,
                            )
                        )
                        known_topics.add(name)
                    elif score > ex.search_score:
                        ex.search_score, ex.matched_query, ex.updated_at = score, q, utcnow()
                session.merge(
                    BronzeFetchLog(
                        cache_key=ckey, source="github", endpoint="/search/topics",
                        item_count=len(items), incomplete_results=bool(data.get("incomplete_results", False)),
                    )
                )
                session.commit()
                time.sleep(search_delay)
                if len(items) < 100:
                    break

        for seed in tqdm(SEED_TOPICS, desc="GitHub co-occurrence"):
            source_tag = f"seed:{seed}"
            for page in range(1, pages_per_seed + 1):
                ckey = f"gh:repos_seed:{seed}:p{page}"
                if not force_refetch and is_cache_fresh(session, ckey, ttl_hours=ttl_hours):
                    continue
                data = gh_get(
                    "/search/repositories",
                    params={
                        "q": f"topic:{seed} archived:false fork:false",
                        "sort": "stars", "order": "desc", "per_page": 100, "page": page,
                    },
                )
                items = data.get("items", [])
                for raw in items:
                    rid = upsert_silver_repo(session, raw, discovery_source="github_topic")
                    for raw_tag in raw.get("topics") or []:
                        tag = raw_tag.strip().lower()
                        if not tag:
                            continue
                        if tag not in known_topics:
                            session.add(SilverTopic(name=tag))
                            known_topics.add(tag)
                        if session.get(SilverRepoTopic, (rid, tag, source_tag)) is None:
                            session.add(SilverRepoTopic(repo_id=rid, topic_name=tag, source=source_tag))
                session.merge(
                    BronzeFetchLog(
                        cache_key=ckey, source="github", endpoint="/search/repositories",
                        item_count=len(items), incomplete_results=bool(data.get("incomplete_results", False)),
                    )
                )
                session.commit()
                time.sleep(search_delay)
                if len(items) < 100:
                    break

        # 4-Stage Topic Pruning Funnel
        recent_cutoff = (utcnow() - timedelta(days=180)).strftime("%Y-%m-%dT%H:%M:%SZ")
        topics_df = pl.DataFrame([t.model_dump() for t in session.exec(select(SilverTopic)).all()])
        repos_df = pl.DataFrame([r.model_dump() for r in session.exec(select(SilverRepo)).all()]).with_columns(
            (pl.col("pushed_at") >= recent_cutoff).alias("is_recent")
        )
        edges_rows = [
            e.model_dump()
            for e in session.exec(select(SilverRepoTopic).where(col(SilverRepoTopic.source).like("seed:%"))).all()
        ]
        if not edges_rows:
            logger.warning("No seed co-occurrence edges found; skipping pruning funnel.")
            return
        edges_df = pl.DataFrame(edges_rows)

        cooccur_df = (
            edges_df.join(repos_df.select(["id", "stars", "is_recent"]), left_on="repo_id", right_on="id", how="left")
            .group_by("topic_name")
            .agg(
                pl.col("repo_id").n_unique().alias("cooccurrence_count"),
                pl.col("source").n_unique().alias("seed_breadth"),
                pl.col("stars").median().fill_null(0.0).alias("median_stars"),
                pl.col("is_recent").mean().fill_null(0.0).alias("recent_repo_share"),
                pl.col("stars").implode().alias("_stars_list"),
            )
            .rename({"topic_name": "name"})
        )

        log_stars = np.array(
            [float(np.sum(np.log1p(np.asarray(s or [], dtype=np.float64)))) for s in cooccur_df["_stars_list"].to_list()],
            dtype=np.float64,
        )
        sig = np.round(
            0.40 * minmax(np.log1p(cooccur_df["cooccurrence_count"].to_numpy().astype(np.float64)))
            + 0.25 * minmax(cooccur_df["seed_breadth"].to_numpy().astype(np.float64))
            + 0.20 * minmax(np.log1p(log_stars))
            + 0.15 * cooccur_df["recent_repo_share"].to_numpy().astype(np.float64),
            4,
        )
        scored = topics_df.select(["name", "description"]).join(
            cooccur_df.drop("_stars_list").with_columns(
                pl.Series("total_log_stars", np.round(log_stars, 2)),
                pl.Series("signal_score", sig),
            ),
            on="name", how="left",
        ).with_columns(
            pl.col("cooccurrence_count").fill_null(0), pl.col("seed_breadth").fill_null(0),
            pl.col("median_stars").fill_null(0.0), pl.col("total_log_stars").fill_null(0.0),
            pl.col("recent_repo_share").fill_null(0.0), pl.col("signal_score").fill_null(0.0),
        )

        for row in scored.iter_rows(named=True):
            t = session.get(SilverTopic, row["name"])
            if t is None:
                continue
            lex = bool(AGENT_LEXICON_RE.search(t.name) or AGENT_LEXICON_RE.search(row["description"] or ""))
            t.cooccurrence_count, t.seed_breadth = int(row["cooccurrence_count"]), int(row["seed_breadth"])
            t.median_stars, t.total_log_stars = float(row["median_stars"]), float(row["total_log_stars"])
            t.recent_repo_share, t.signal_score, t.lexicon_match = float(row["recent_repo_share"]), float(row["signal_score"]), lex
            if t.name in EXCLUDED_TOPICS and t.name not in CORE_ALLOWLIST:
                t.status, t.prune_reason = "pruned", "blocklist:generic_or_broad"
            elif t.name in CORE_ALLOWLIST:
                t.status, t.prune_reason = "candidate", ""
            elif t.cooccurrence_count < 2 and not lex:
                t.status, t.prune_reason = "pruned", "low_signal:single_hit_non_lexicon"
            else:
                t.status, t.prune_reason = "candidate", ""
            t.updated_at = utcnow()
        session.commit()

        candidates = sorted(
            session.exec(select(SilverTopic).where(SilverTopic.status == "candidate")).all(),
            key=lambda t: (t.name in CORE_ALLOWLIST, t.lexicon_match, t.signal_score, t.cooccurrence_count),
            reverse=True,
        )
        selected = candidates[:top_candidates]
        for name in tqdm(
            [t.name for t in selected if force_refetch or t.repo_count is None or not is_cache_fresh(session, f"gh:topic_count:{t.name}", ttl_hours=720.0)],
            desc="Profiling topic counts",
        ):
            data = gh_get("/search/repositories", params={"q": f"topic:{name} archived:false fork:false", "per_page": 1})
            t = session.get(SilverTopic, name)
            if t is not None:
                rc = int(data.get("total_count", 0))
                t.repo_count = rc
                t.smoothed_precision = round(t.cooccurrence_count / (rc + 50.0), 5)
                t.log_lift = round(float(np.log((t.cooccurrence_count + 1.0) / (rc + 50.0))), 3)
                t.updated_at = utcnow()
                session.merge(BronzeFetchLog(cache_key=f"gh:topic_count:{name}", source="github", endpoint="/search/repositories", item_count=1))
                session.commit()
            time.sleep(search_delay)

        profiled = [session.get(SilverTopic, t.name) for t in selected]
        profiled_valid = [t for t in profiled if t is not None and t.repo_count is not None]
        min_repos, max_repos, min_prec = compute_adaptive_topic_bounds(
            [int(t.repo_count or 0) for t in profiled_valid],
            [float(t.smoothed_precision or 0.0) for t in profiled_valid],
        )
        logger.info(f"Adaptive topic bounds -> min_repos={min_repos:,}, max_repos={max_repos:,}, min_precision={min_prec:.4f}")

        borderline = []
        for t in profiled_valid:
            rc = int(t.repo_count or 0)
            if t.name in CORE_ALLOWLIST:
                t.status, t.prune_reason = "keep", ""
            elif rc < min_repos:
                t.status, t.prune_reason = "pruned", f"too_small:<{min_repos}_repos"
            elif rc > max_repos:
                t.status, t.prune_reason = "pruned", f"too_broad:>{max_repos}_repos"
            elif (t.smoothed_precision or 0.0) < min_prec and not t.lexicon_match:
                t.status, t.prune_reason = "pruned", f"low_specificity:<{min_prec:.4f}_non_lexicon"
            elif t.lexicon_match and (t.smoothed_precision or 0.0) >= min_prec:
                t.status, t.prune_reason = "keep", ""
            else:
                t.status, t.prune_reason = "review", "borderline:needs_sample_audit"
                borderline.append(t.name)
        session.commit()

        for name in tqdm(
            [n for n in borderline[:20] if (bt := session.get(SilverTopic, n)) is not None and (force_refetch or bt.sample_agent_precision is None)],
            desc="Sample-auditing borderline",
        ):
            items = gh_get(
                "/search/repositories",
                params={"q": f"topic:{name} archived:false fork:false", "sort": "stars", "order": "desc", "per_page": 10},
            ).get("items", [])
            hits = sum(
                1
                for r in items
                if ({x.lower() for x in (r.get("topics") or [])} & CORE_ALLOWLIST)
                or AGENT_LEXICON_RE.search(r.get("description") or "")
            )
            prec = hits / len(items) if items else 0.0
            w_lcb = wilson_lower_bound(hits, len(items), z=1.645)
            t = session.get(SilverTopic, name)
            if t is not None:
                t.sample_agent_precision = round(prec, 3)
                # Wilson 90% LCB >= 0.15 statistically separates >=4/10 agent repos from <=10% generic noise
                passed_audit = (w_lcb >= 0.15) or (len(items) < 5 and prec >= 0.50)
                t.status, t.prune_reason = ("keep", "") if passed_audit else ("pruned", f"failed_sample_audit:{prec:.0%}_wilson_lcb={w_lcb:.2f}")
                session.commit()
            time.sleep(search_delay)

        approved = sorted(
            session.exec(select(SilverTopic).where(SilverTopic.status == "keep")).all(),
            key=lambda t: (t.signal_score, t.cooccurrence_count), reverse=True,
        )
        for t in tqdm(approved[:harvest_top_k], desc="Harvesting top GitHub repos"):
            ckey = f"gh:harvest:{t.name}:stars>={min_stars}:p1"
            if not force_refetch and is_cache_fresh(session, ckey, ttl_hours=24.0):
                continue
            items = gh_get(
                "/search/repositories",
                params={
                    "q": f"topic:{t.name} stars:>={min_stars} archived:false fork:false",
                    "sort": "stars", "order": "desc", "per_page": 100, "page": 1,
                },
            ).get("items", [])
            for raw in items:
                rid = upsert_silver_repo(session, raw, discovery_source="github_topic")
                for raw_tag in raw.get("topics") or []:
                    tag = raw_tag.strip().lower()
                    if tag and tag not in known_topics:
                        session.add(SilverTopic(name=tag))
                        known_topics.add(tag)
                    if tag and session.get(SilverRepoTopic, (rid, tag, f"harvest:{t.name}")) is None:
                        session.add(SilverRepoTopic(repo_id=rid, topic_name=tag, source=f"harvest:{t.name}"))
            session.merge(BronzeFetchLog(cache_key=ckey, source="github", endpoint="/search/repositories", item_count=len(items)))
            session.commit()
            time.sleep(search_delay)

    logger.success(f"GitHub discovery, 4-stage pruning & harvest complete ({len(approved)} approved topics).")


def run_backfill_and_readmes(
    backfill_top_n: int = 250,
    readme_top_n: int = 150,
    cache_ttl_hours: float = 720.0,
    refresh_stale_top_n: int = 100,
    stale_ttl_hours: float = 168.0,
) -> None:
    _, core_delay = get_github_delays()
    with Session(engine) as session:
        existing_gh = set(session.exec(select(SilverRepo.full_name_lower)).all())
        reg_rows = [r.model_dump() for r in session.exec(select(SilverRegistryListing)).all()]

        gap_list = (
            pl.DataFrame(reg_rows)
            .filter(pl.col("github_full_name_lower") != "")
            .group_by("github_full_name_lower")
            .agg(
                pl.col("source").n_unique().alias("source_cnt"),
                pl.col("is_official").any().alias("has_official"),
                pl.col("registry_stars").max().alias("max_stars"),
                pl.col("downloads").sum().alias("total_dl"),
            )
            .filter(~pl.col("github_full_name_lower").is_in(list(existing_gh)))
            .sort(["has_official", "source_cnt", "max_stars", "total_dl"], descending=True)["github_full_name_lower"]
            .to_list()
            if reg_rows
            else []
        )

        to_backfill = [
            f for f in gap_list
            if not is_cache_fresh(session, f"gh:backfill:{f}", ttl_hours=cache_ttl_hours)
        ][:backfill_top_n]

        if refresh_stale_top_n > 0:
            stale_cutoff = utcnow() - timedelta(hours=stale_ttl_hours)
            existing_sorted = sorted(
                session.exec(select(SilverRepo).where((SilverRepo.is_archived == False) & (SilverRepo.is_fork == False))).all(),  # noqa: E712
                key=lambda r: r.stars,
                reverse=True,
            )
            stale_targets = [
                r.full_name_lower
                for r in existing_sorted
                if (upd := ensure_utc(r.updated_at)) is None or upd < stale_cutoff
            ][:refresh_stale_top_n]
            seen_bf = set(to_backfill)
            to_backfill.extend(f for f in stale_targets if f not in seen_bf)

        known_topics = set(session.exec(select(SilverTopic.name)).all())
        ok_n, not_mod_n, skip_n, err_n = 0, 0, 0, 0
        max_conc = 6 if core_delay <= 0.3 else 2
        ctrl = AdaptiveRateController(max_concurrency=max_conc, base_delay_s=core_delay / max_conc)

        bf_etags: dict[str, str] = {}
        for full_lower in to_backfill:
            if (prev_log := session.get(BronzeFetchLog, f"gh:backfill:{full_lower}")) is not None and prev_log.etag:
                bf_etags[full_lower] = prev_log.etag

        async def _fetch_repo(client: httpx.AsyncClient, full_lower: str) -> dict:
            hdrs = {"If-None-Match": bf_etags[full_lower]} if full_lower in bf_etags else {}
            resp = await client.get(f"/repos/{full_lower}", headers=hdrs)
            if resp.status_code == 304:
                return {"_not_modified": True, "_etag": resp.headers.get("ETag") or bf_etags.get(full_lower, "")}
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict) and (etag := resp.headers.get("ETag")):
                data["_etag"] = etag
            return data

        bf_results = run_async(
            async_http2_map(to_backfill, "https://api.github.com", GH_HEADERS, _fetch_repo, ctrl, desc="Backfilling gap repos (HTTP/2)")
        )
        for full_lower, raw, exc in bf_results:
            ckey = f"gh:backfill:{full_lower}"
            if exc is None and isinstance(raw, dict):
                etag = str(raw.get("_etag") or bf_etags.get(full_lower) or "")
                if raw.get("_not_modified"):
                    existing_repo = session.exec(select(SilverRepo).where(SilverRepo.full_name_lower == full_lower)).first()
                    if existing_repo is not None:
                        existing_repo.updated_at = utcnow()
                    session.merge(BronzeFetchLog(cache_key=ckey, source="github", endpoint="/repos/{owner}/{repo}", http_status=304, item_count=0, etag=etag))
                    not_mod_n += 1
                    continue
                clean_raw = {k: v for k, v in raw.items() if k != "_etag"} if "_etag" in raw else raw
                rid = upsert_silver_repo(session, clean_raw, discovery_source="registry_backfill")
                for raw_tag in raw.get("topics") or []:
                    tag = raw_tag.strip().lower()
                    if tag and tag not in known_topics:
                        session.add(SilverTopic(name=tag))
                        known_topics.add(tag)
                    if tag and session.get(SilverRepoTopic, (rid, tag, "registry_backfill")) is None:
                        session.add(SilverRepoTopic(repo_id=rid, topic_name=tag, source="registry_backfill"))
                session.merge(BronzeFetchLog(cache_key=ckey, source="github", endpoint="/repos/{owner}/{repo}", http_status=200, item_count=1, etag=etag))
                ok_n += 1
            elif isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (404, 410, 451):
                session.merge(BronzeFetchLog(cache_key=ckey, source="github", endpoint="/repos/{owner}/{repo}", http_status=exc.response.status_code, item_count=0))
                skip_n += 1
            elif exc is not None:
                err_n += 1
        session.commit()
        if err_n:
            logger.warning(f"Backfill encountered {err_n} transient/unexpected fetch error(s); will retry on next run.")

        MAX_README_CHARS = 150_000
        top_repos = sorted(
            session.exec(select(SilverRepo).where((SilverRepo.is_archived == False) & (SilverRepo.is_fork == False))).all(),  # noqa: E712
            key=lambda r: r.stars, reverse=True,
        )
        rm_targets = [
            (r.id, r.full_name) for r in top_repos[:readme_top_n]
            if not is_cache_fresh(session, f"gh:readme:{r.id}", ttl_hours=cache_ttl_hours)
        ]
        rm_etags: dict[int, str] = {}
        for rid, _fn in rm_targets:
            if (prev_rm := session.get(BronzeFetchLog, f"gh:readme:{rid}")) is not None and prev_rm.etag:
                rm_etags[rid] = prev_rm.etag

        async def _fetch_readme(client: httpx.AsyncClient, pair: tuple[int, str]) -> tuple[str | None, str]:
            hdrs = {"Accept": "application/vnd.github.raw+json"}
            if pair[0] in rm_etags:
                hdrs["If-None-Match"] = rm_etags[pair[0]]
            resp = await client.get(f"/repos/{pair[1]}/readme", headers=hdrs)
            if resp.status_code == 304:
                return None, resp.headers.get("ETag") or rm_etags.get(pair[0], "")
            resp.raise_for_status()
            return resp.text, resp.headers.get("ETag") or ""

        rm_results = run_async(
            async_http2_map(rm_targets, "https://api.github.com", GH_HEADERS, _fetch_readme, ctrl, desc="Caching top READMEs (HTTP/2)")
        )
        rm_ok, rm_not_mod, rm_skip, rm_err = 0, 0, 0, 0
        for (repo_id, _full_name), payload, exc in rm_results:
            ckey = f"gh:readme:{repo_id}"
            if exc is None and isinstance(payload, tuple):
                md_text, etag = payload
                if md_text is None:
                    session.merge(BronzeFetchLog(cache_key=ckey, source="github", endpoint="/repos/{owner}/{repo}/readme", http_status=304, item_count=0, etag=etag))
                    rm_not_mod += 1
                    continue
                true_len = len(md_text)
                if true_len > MAX_README_CHARS:
                    md_text = md_text[:MAX_README_CHARS] + "\n\n<!-- truncated by agent-resources-db -->"
                session.merge(
                    SilverRepoReadme(
                        repo_id=repo_id,
                        readme_sha=payload_sha256(md_text)[:16],
                        readme_chars=true_len,
                        readme_text=md_text,
                        fetched_at=utcnow(),
                    )
                )
                session.merge(BronzeFetchLog(cache_key=ckey, source="github", endpoint="/repos/{owner}/{repo}/readme", http_status=200, item_count=1, etag=etag))
                rm_ok += 1
            elif exc is None and isinstance(payload, str):
                true_len = len(payload)
                md_text = payload[:MAX_README_CHARS] + "\n\n<!-- truncated by agent-resources-db -->" if true_len > MAX_README_CHARS else payload
                session.merge(
                    SilverRepoReadme(
                        repo_id=repo_id,
                        readme_sha=payload_sha256(md_text)[:16],
                        readme_chars=true_len,
                        readme_text=md_text,
                        fetched_at=utcnow(),
                    )
                )
                session.merge(BronzeFetchLog(cache_key=ckey, source="github", endpoint="/repos/{owner}/{repo}/readme", http_status=200, item_count=1))
                rm_ok += 1
            elif isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (404, 410, 451):
                session.merge(BronzeFetchLog(cache_key=ckey, source="github", endpoint="/repos/{owner}/{repo}/readme", http_status=exc.response.status_code, item_count=0))
                rm_skip += 1
            elif exc is not None:
                rm_err += 1
        session.commit()
        if rm_err:
            logger.warning(f"README fetch encountered {rm_err} transient/unexpected error(s); will retry on next run.")

    logger.success(
        f"Backfill: +{ok_n} repos ({not_mod_n} 304s, {skip_n} 404s, {err_n} errs) | "
        f"READMEs: +{rm_ok} cached ({rm_not_mod} 304s, {rm_skip} missing, {rm_err} errs)"
    )
