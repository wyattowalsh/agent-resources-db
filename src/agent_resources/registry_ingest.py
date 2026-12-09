"""Ingests 8 pluggable external directories into Bronze + unified SilverRegistryListing."""
from __future__ import annotations

import io
import json
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx
import polars as pl
from sqlmodel import Session, select
from tqdm.auto import tqdm

from . import clients as _clients
from .clients import (
    PUBLIC_JSON_HEADERS,
    AdaptiveRateController,
    async_http2_map,
    fetch_bytes,
    gh_get,
    gh_get_raw,
    glama_get,
    logger,
    official_mcp_get,
    payload_sha256,
    run_async,
    stealth_browser_fetch,
    stealth_get_text,
    utcnow,
)
from .models import BronzeFetchLog, SilverRegistryListing, engine, is_cache_fresh, parse_github_repo_url, upsert_bronze
from .plugins import SourceSpec, register_source

_SITEMAP_LOC_RE = re.compile(r"<loc>\s*([^<\s]+)\s*</loc>", re.IGNORECASE)

# High-recall query terms for skills.sh credential-free /api/search endpoint
SKILLS_SH_SEED_QUERIES = [
    "agent", "skill", "mcp", "claude", "codex", "cursor", "gemini", "openai",
    "python", "typescript", "react", "nextjs", "rust", "docker", "aws", "sql",
    "git", "test", "review", "debug", "security", "design", "ui", "seo",
    "api", "browser", "playwright", "memory", "rag", "workflow", "deploy",
    "supabase", "postgres", "stripe", "figma", "pdf", "pptx", "xlsx", "mermaid",
    "obsidian", "terraform", "k8s", "llm", "eval", "prompt", "github",
]


def _extract_meta(meta: dict) -> dict:
    if not isinstance(meta, dict):
        return {}
    out: dict = {}
    for k, v in meta.items():
        if isinstance(v, dict):
            out.update(v)
        else:
            out[k] = v
    return out


def _upsert_mcp_item(session: Session, source: str, endpoint: str, item: dict, is_official_reg: bool = False) -> None:
    raw_srv = item.get("server")
    srv: dict = raw_srv if isinstance(raw_srv, dict) else item
    raw_meta = item.get("_meta")
    meta: dict = raw_meta if isinstance(raw_meta, dict) else {}
    flat = _extract_meta(meta)
    name = str(srv.get("name") or "")
    version = str(srv.get("version") or "")
    ext_id = str(srv.get("id") or flat.get("id") or srv.get("url") or f"{name}@{version}".strip("@") or payload_sha256(item)[:16])

    upsert_bronze(session, source, ext_id, endpoint, item)
    repo_obj = srv.get("repository")
    repo_url = str(repo_obj.get("url") or "") if isinstance(repo_obj, dict) else str(srv.get("source_code_url") or "")
    subfolder = str(repo_obj.get("subfolder") or "") if isinstance(repo_obj, dict) else ""
    gh_full, parsed_sub = parse_github_repo_url(repo_url)

    packages = srv.get("packages") or []
    pkg_reg = str(srv.get("package_registry") or "")
    pkg_name = str(srv.get("package_name") or "")
    if not pkg_reg and isinstance(packages, list) and packages and isinstance(packages[0], dict):
        pkg_reg = str(packages[0].get("registryType") or packages[0].get("registry_type") or packages[0].get("registry_name") or "")
        pkg_name = str(packages[0].get("identifier") or packages[0].get("name") or "")

    remotes = srv.get("remotes") or []
    canonical_url = str(srv.get("url") or flat.get("url") or flat.get("pulsemcp_url") or "")
    if is_official_reg and not canonical_url and name:
        canonical_url = f"https://registry.modelcontextprotocol.io/v0.1/servers/{name}/versions/{version or 'latest'}"

    session.merge(
        SilverRegistryListing(
            source=source, external_id=ext_id, listing_type="mcp_server",
            name=name, title=str(srv.get("title") or name), version=version,
            description=str(srv.get("description") or srv.get("short_description") or "")[:1000],
            canonical_url=canonical_url, repo_url=repo_url,
            github_full_name_lower=gh_full, repo_subpath=subfolder or parsed_sub,
            package_registry=pkg_reg, package_name=pkg_name,
            downloads=int(srv.get("package_download_count") or flat.get("package_download_count") or flat.get("downloads") or 0),
            registry_stars=int(srv.get("github_stars") or flat.get("github_stars") or flat.get("stars") or 0),
            remotes_count=len(remotes) if isinstance(remotes, list) else 0,
            is_official=is_official_reg or bool(flat.get("isOfficial")),
            attributes_json=json.dumps(list(meta.keys()) if meta else []),
            updated_at=utcnow(),
        )
    )


def _should_sync_cursor(session: Session, ckey: str, ttl_hours: float, reset_cursors: bool) -> tuple[bool, str]:
    st = session.get(BronzeFetchLog, ckey)
    if reset_cursors or st is None:
        return True, ""
    if st.incomplete_results and st.next_cursor:
        return True, st.next_cursor
    if not is_cache_fresh(session, ckey, ttl_hours=ttl_hours):
        return True, ""
    return False, ""


def _gh_fetch_json_file(owner_repo: str, path: str) -> dict | list | None:
    try:
        return json.loads(gh_get_raw(f"/repos/{owner_repo}/contents/{path}"))
    except Exception:
        return None


def _ingest_github_catalog(
    session: Session,
    source_name: str,
    owner_repo: str,
    marketplace_paths: list[str],
    listing_type: str,
    is_official: bool = True,
    is_deprecated: bool = False,
    ttl_hours: float = 24.0,
    force_refetch: bool = False,
) -> int:
    ckey = f"dir:{source_name}:{owner_repo}"
    if not force_refetch and is_cache_fresh(session, ckey, ttl_hours=ttl_hours):
        return 0
    added = 0
    seen_folders: set[str] = set()
    seen_slugs: set[str] = set()

    for mpath in marketplace_paths:
        manifest = _gh_fetch_json_file(owner_repo, mpath)
        entries = (
            manifest if isinstance(manifest, list)
            else (manifest.get("plugins") or manifest.get("skills") or manifest.get("items") or [])
            if isinstance(manifest, dict) else []
        )
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            slug = str(entry.get("name") or entry.get("id") or "")
            if not slug:
                continue
            ext_id = f"{owner_repo}:{slug}"
            upsert_bronze(session, source_name, ext_id, f"github:{owner_repo}/{mpath}", entry)
            src = entry.get("source") or entry.get("repository")
            repo_url, subpath = f"https://github.com/{owner_repo}", str(entry.get("path") or "")
            if isinstance(src, str):
                if "github.com" in src:
                    repo_url = src
                else:
                    subpath = src.lstrip("./")
            elif isinstance(src, dict):
                if src.get("url"):
                    repo_url = str(src["url"])
                elif src.get("repo"):
                    repo_url = f"https://github.com/{src['repo']}"
                subpath = str(src.get("path") or subpath)
            gh_full, parsed_sub = parse_github_repo_url(repo_url)
            norm_sub = (subpath or parsed_sub).strip("/")
            if norm_sub:
                seen_folders.add(norm_sub.lower())
            seen_slugs.add(slug.lower())
            session.merge(
                SilverRegistryListing(
                    source=source_name, external_id=ext_id, listing_type=listing_type,
                    name=slug, title=str(entry.get("displayName") or entry.get("title") or slug),
                    version=str(entry.get("version") or ""),
                    description=str(entry.get("description") or "")[:1000],
                    canonical_url=f"https://github.com/{owner_repo}/tree/main/{norm_sub}".rstrip("/"),
                    repo_url=repo_url, github_full_name_lower=gh_full or owner_repo.lower(),
                    repo_subpath=norm_sub,
                    is_official=is_official, is_deprecated=is_deprecated,
                    attributes_json=json.dumps([mpath, "deprecated_catalog"] if is_deprecated else [mpath]),
                    updated_at=utcnow(),
                )
            )
            added += 1

    try:
        tree_resp = gh_get(f"/repos/{owner_repo}/git/trees/HEAD", params={"recursive": 1})
        if tree_resp.get("truncated"):
            logger.warning(f"GitHub recursive tree truncated for {owner_repo}; some deep files may be omitted.")
        tree = tree_resp.get("tree", [])
        for node in tree:
            p = node.get("path", "")
            if p.endswith("SKILL.md") or p.endswith("plugin.json") or (owner_repo == "modelcontextprotocol/servers" and p.startswith("src/") and p.endswith("README.md")):
                folder = str(Path(p).parent).strip("/")
                if folder.endswith((".claude-plugin", ".codex-plugin")):
                    folder = str(Path(folder).parent).strip("/")
                slug = Path(folder).name or owner_repo.split("/")[-1]
                if folder.lower() in seen_folders or slug.lower() in seen_slugs:
                    continue
                seen_folders.add(folder.lower())
                ext_id = f"{owner_repo}:{folder}"
                upsert_bronze(session, source_name, ext_id, f"github_tree:{owner_repo}", {"path": p, "sha": node.get("sha")})
                resolved_type = "skill" if p.endswith("SKILL.md") else ("plugin" if p.endswith("plugin.json") else listing_type)
                session.merge(
                    SilverRegistryListing(
                        source=source_name, external_id=ext_id,
                        listing_type=resolved_type,
                        name=slug, title=slug,
                        canonical_url=f"https://github.com/{owner_repo}/tree/main/{folder}",
                        repo_url=f"https://github.com/{owner_repo}",
                        github_full_name_lower=owner_repo.lower(),
                        repo_subpath=folder,
                        is_official=is_official, is_deprecated=is_deprecated,
                        attributes_json=json.dumps(["deprecated_catalog"] if is_deprecated else ["git_tree"]),
                        updated_at=utcnow(),
                    )
                )
                added += 1
    except Exception as e:
        logger.warning(f"Tree scan failed for {owner_repo}: {e}")

    session.merge(BronzeFetchLog(cache_key=ckey, source=source_name, endpoint=f"github:{owner_repo}", item_count=added))
    session.commit()
    time.sleep(0.05)
    return added


# ==============================================================================
# REGISTERED BUILT-IN SOURCE PLUGINS (8 EXTERNAL DIRECTORIES)
# ==============================================================================
@register_source(
    SourceSpec(
        name="official_mcp",
        label="Official MCP Registry",
        group="mcp_registry",
        is_official=True,
        description="Unauthenticated Official Model Context Protocol server registry + reference monorepo.",
    )
)
def sync_official_mcp(
    *,
    max_pages: int | None = 50,
    official_max_pages: int | None = None,
    ttl_hours: float = 24.0,
    reset_cursors: bool = False,
    **_kw: object,
) -> int:
    if official_max_pages is not None:
        max_pages = official_max_pages
    total = 0
    with Session(engine) as session:
        ckey = "official_mcp:v0.1/servers:cursor"
        should_run, cursor = _should_sync_cursor(session, ckey, ttl_hours, reset_cursors)
        if should_run:
            pages = 0
            pbar = tqdm(total=max_pages, desc="Official MCP Registry", unit="page")
            try:
                while max_pages is None or pages < max_pages:
                    params: dict[str, object] = {"limit": 100}
                    if cursor:
                        params["cursor"] = cursor
                    data = official_mcp_get("/v0.1/servers", params=params)
                    items = data.get("servers") or []
                    for it in items:
                        _upsert_mcp_item(session, "official_mcp", "/v0.1/servers", it, is_official_reg=True)
                    total += len(items)
                    next_cur = str((data.get("metadata") or {}).get("nextCursor") or "")
                    has_next = bool(next_cur) and len(items) > 0
                    session.merge(BronzeFetchLog(cache_key=ckey, source="official_mcp", endpoint="/v0.1/servers", item_count=len(items), incomplete_results=has_next, next_cursor=next_cur))
                    session.commit()
                    pages += 1
                    pbar.update(1)
                    if not has_next:
                        break
                    cursor = next_cur
                    time.sleep(0.10)
            finally:
                pbar.close()
        total += _ingest_github_catalog(
            session, "official_mcp", "modelcontextprotocol/servers",
            [], "mcp_server", True, False, ttl_hours, reset_cursors,
        )
    return total


@register_source(
    SourceSpec(
        name="glama",
        label="Glama.ai MCP Directory",
        group="mcp_registry",
        requires_secret="GLAMA_API_KEY",
        attribution_url="https://glama.ai",
        description="Glama.ai /v1/servers MCP directory with canonical glama_url license attribution.",
    )
)
def sync_glama(
    *,
    max_pages: int | None = 50,
    glama_max_pages: int | None = None,
    ttl_hours: float = 24.0,
    reset_cursors: bool = False,
    **_kw: object,
) -> int:
    if glama_max_pages is not None:
        max_pages = glama_max_pages
    if not _clients.GLAMA_API_KEY:
        logger.warning("Skipping Glama.ai (GLAMA_API_KEY not set).")
        return 0
    total = 0
    with Session(engine) as session:
        ckey = "glama:v1/servers:cursor"
        should_run, cursor = _should_sync_cursor(session, ckey, ttl_hours, reset_cursors)
        if should_run:
            pages = 0
            pbar = tqdm(total=max_pages, desc="Glama.ai /v1/servers", unit="page")
            try:
                while max_pages is None or pages < max_pages:
                    params: dict[str, object] = {"first": 100}
                    if cursor:
                        params["after"] = cursor
                    data = glama_get("/v1/servers", params=params)
                    items = data.get("servers") or []
                    pinfo = data.get("pageInfo") or {}
                    for srv in items:
                        ext_id = str(srv.get("id") or f"{srv.get('namespace', '')}/{srv.get('slug', '')}")
                        upsert_bronze(session, "glama", ext_id, "/v1/servers", srv)
                        repo_obj = srv.get("repository") or {}
                        repo_url = repo_obj.get("url", "") if isinstance(repo_obj, dict) else ""
                        gh_full, subpath = parse_github_repo_url(repo_url)
                        raw_attrs = srv.get("attributes") or []
                        norm_attrs = [str(a) if not isinstance(a, dict) else str(a.get("name") or a.get("id") or a) for a in raw_attrs]
                        tools = srv.get("tools") or []
                        ns = str(srv.get("namespace") or "")
                        sl = str(srv.get("slug") or "")
                        glama_url = str(srv.get("url") or (f"https://glama.ai/mcp/servers/{ns}/{sl}" if ns and sl else ""))
                        session.merge(
                            SilverRegistryListing(
                                source="glama", external_id=ext_id, listing_type="mcp_server",
                                name=str(srv.get("name") or ""), title=str(srv.get("name") or ""),
                                description=str(srv.get("description") or "")[:1000],
                                canonical_url=glama_url, repo_url=str(repo_url or ""),
                                github_full_name_lower=gh_full, repo_subpath=subpath,
                                tools_count=len(tools) if isinstance(tools, list) else 0,
                                is_official=any("official" in a.lower() for a in norm_attrs),
                                attributes_json=json.dumps(norm_attrs), updated_at=utcnow(),
                            )
                        )
                    total += len(items)
                    has_next = bool(pinfo.get("hasNextPage", False))
                    next_cur = str(pinfo.get("endCursor") or "") if has_next else ""
                    session.merge(BronzeFetchLog(cache_key=ckey, source="glama", endpoint="/v1/servers", item_count=len(items), incomplete_results=has_next, next_cursor=next_cur))
                    session.commit()
                    pages += 1
                    pbar.update(1)
                    if not has_next or not next_cur:
                        break
                    cursor = next_cur
                    time.sleep(0.05)
            finally:
                pbar.close()
    return total


MCPTOPLIST_PARQUET_URL = "https://huggingface.co/datasets/BIFF-AI/mcptoplist/resolve/main/servers.parquet"


@register_source(
    SourceSpec(
        name="pulsemcp",
        label="PulseMCP Directory (via mcptoplist.com CC BY 4.0)",
        group="mcp_registry",
        attribution_url="https://mcptoplist.com",
        description="Credential-free PulseMCP server catalog from the daily CC BY 4.0 BIFF-AI/mcptoplist Parquet dataset.",
    )
)
def sync_pulsemcp(
    *,
    max_pages: int | None = None,
    pulsemcp_max_pages: int | None = None,
    ttl_hours: float = 24.0,
    reset_cursors: bool = False,
    **_kw: object,
) -> int:
    if pulsemcp_max_pages is not None:
        max_pages = pulsemcp_max_pages
    row_cap = None if max_pages is None else max(max_pages * 100, 100)
    added = 0
    with Session(engine) as session:
        ckey = "pulsemcp:mcptoplist:servers.parquet"
        prev = session.get(BronzeFetchLog, ckey)
        needs_upgrade = prev is not None and (
            prev.incomplete_results or (row_cap is None and prev.item_count == 5000)
        )
        if not reset_cursors and not needs_upgrade and is_cache_fresh(session, ckey, ttl_hours=ttl_hours):
            return 0

        raw_bytes = fetch_bytes(MCPTOPLIST_PARQUET_URL)
        df = pl.read_parquet(io.BytesIO(raw_bytes))
        if "on_pulsemcp" not in df.columns:
            logger.warning("mcptoplist servers.parquet missing 'on_pulsemcp' column; skipping PulseMCP ingest.")
            return 0

        filt = pl.col("on_pulsemcp").fill_null(False)
        if "is_active" in df.columns:
            filt = filt & pl.col("is_active").fill_null(True)
        pulse_df = df.filter(filt)
        total_matching = pulse_df.height
        if "repo_stars_current" in pulse_df.columns:
            pulse_df = pulse_df.sort("repo_stars_current", descending=True, nulls_last=True)
        if row_cap is not None:
            pulse_df = pulse_df.head(row_cap)

        for row in pulse_df.iter_rows(named=True):
            ext_id = str(row.get("canonical_server_key") or row.get("name") or "")
            if not ext_id:
                continue
            name = str(row.get("name") or ext_id)
            repo_url = str(row.get("repo_url") or "")
            gh_full, subpath = parse_github_repo_url(repo_url)
            stars_val = int(row.get("repo_stars_current") or 0)
            is_off = bool(row.get("on_official_mcp_registry") or False)
            rec_payload = {
                "canonical_server_key": ext_id,
                "name": name,
                "repo_url": repo_url,
                "repo_stars_current": stars_val,
                "mcptoplist_rank": row.get("mcptoplist_rank"),
                "first_seen": str(row.get("first_seen") or ""),
                "attribution": "MCP Ecosystem Dataset, mcptoplist.com (CC BY 4.0)",
            }
            upsert_bronze(session, "pulsemcp", ext_id, MCPTOPLIST_PARQUET_URL, rec_payload)
            session.merge(
                SilverRegistryListing(
                    source="pulsemcp",
                    external_id=ext_id,
                    listing_type="mcp_server",
                    name=name,
                    title=name,
                    description="",
                    canonical_url="https://mcptoplist.com",
                    repo_url=repo_url,
                    github_full_name_lower=gh_full,
                    repo_subpath=subpath,
                    registry_stars=stars_val,
                    is_official=is_off,
                    attributes_json=json.dumps(["mcptoplist_cc_by_4", "on_pulsemcp"]),
                    updated_at=utcnow(),
                )
            )
            added += 1

        truncated = row_cap is not None and total_matching > added
        session.merge(
            BronzeFetchLog(
                cache_key=ckey,
                source="pulsemcp",
                endpoint=MCPTOPLIST_PARQUET_URL,
                item_count=added,
                incomplete_results=truncated,
            )
        )
        session.commit()
    logger.info(f"PulseMCP (via BIFF-AI/mcptoplist CC BY 4.0) -> +{added:,} MCP server listings")
    return added


@register_source(
    SourceSpec(
        name="anthropic_official",
        label="Anthropic Official Directories",
        group="directory_catalog",
        is_official=True,
        description="Anthropic official claude-plugins-official and skills GitHub catalogs.",
    )
)
def sync_anthropic_official(*, ttl_hours: float = 24.0, force_refetch: bool = False, **_kw: object) -> int:
    with Session(engine) as session:
        a1 = _ingest_github_catalog(session, "anthropic_official", "anthropics/claude-plugins-official", [".claude-plugin/marketplace.json"], "plugin", True, False, ttl_hours, force_refetch)
        a2 = _ingest_github_catalog(session, "anthropic_official", "anthropics/skills", [".claude-plugin/marketplace.json"], "skill", True, False, ttl_hours, force_refetch)
        return a1 + a2


@register_source(
    SourceSpec(
        name="openai_official",
        label="OpenAI Official Directories",
        group="directory_catalog",
        is_official=True,
        description="OpenAI official plugins catalog (active) and legacy skills catalog (deprecated).",
    )
)
def sync_openai_official(*, ttl_hours: float = 24.0, force_refetch: bool = False, **_kw: object) -> int:
    with Session(engine) as session:
        o1 = _ingest_github_catalog(session, "openai_official", "openai/plugins", [".agents/plugins/marketplace.json", ".agents/plugins/api_marketplace.json"], "plugin", True, False, ttl_hours, force_refetch)
        o2 = _ingest_github_catalog(session, "openai_official", "openai/skills", [], "skill", True, True, ttl_hours, force_refetch)
        return o1 + o2


@register_source(
    SourceSpec(
        name="agentic_awesome_skills",
        label="sickn33/agentic-awesome-skills",
        group="directory_catalog",
        description="Curated catalog of 3,288+ reusable SKILL.md agent playbooks.",
    )
)
def sync_agentic_awesome_skills(*, ttl_hours: float = 24.0, force_refetch: bool = False, **_kw: object) -> int:
    with Session(engine) as session:
        return _ingest_github_catalog(
            session, "agentic_awesome_skills", "sickn33/agentic-awesome-skills",
            ["skills_index.json", "catalog.json", ".claude-plugin/marketplace.json"],
            "skill", False, False, ttl_hours, force_refetch,
        )


@register_source(
    SourceSpec(
        name="skills_sh",
        label="skills.sh Search Index",
        group="directory_catalog",
        description="Credential-free concurrent HTTP/2 sweep of skills.sh /api/search.",
    )
)
def sync_skills_sh(*, ttl_hours: float = 24.0, force_refetch: bool = False, **_kw: object) -> int:
    skills_added = 0
    with Session(engine) as session:
        pending_queries = [
            q for q in SKILLS_SH_SEED_QUERIES
            if force_refetch or not is_cache_fresh(session, f"skills_sh:search:{q}", ttl_hours=ttl_hours)
        ]
        if pending_queries:
            skills_ctrl = AdaptiveRateController(max_concurrency=6, base_delay_s=0.08)

            async def _fetch_skill_q(client: httpx.AsyncClient, q: str) -> dict:
                resp = await client.get("/api/search", params={"q": q, "limit": 100})
                resp.raise_for_status()
                return resp.json()

            sk_results = run_async(
                async_http2_map(pending_queries, "https://skills.sh", PUBLIC_JSON_HEADERS, _fetch_skill_q, skills_ctrl, desc="skills.sh /api/search (HTTP/2)")
            )
            for q, payload, exc in sk_results:
                if exc is not None or not isinstance(payload, dict):
                    logger.warning(f"skills.sh search '{q}' failed ({type(exc).__name__}: {exc})")
                    continue
                batch = payload.get("skills") or []
                for sk in batch:
                    src = str(sk.get("source") or sk.get("topSource") or "")
                    sk_name = str(sk.get("name") or sk.get("skillId") or sk.get("id") or "")
                    ext_id = f"{src}/{sk_name}".strip("/") or payload_sha256(sk)[:16]
                    upsert_bronze(session, "skills_sh", ext_id, "/api/search", sk)
                    gh_full, subpath = parse_github_repo_url(src if "github.com" in src else f"https://github.com/{src}" if "/" in src else "")
                    session.merge(
                        SilverRegistryListing(
                            source="skills_sh", external_id=ext_id, listing_type="skill",
                            name=sk_name, title=str(sk.get("title") or sk_name),
                            description=str(sk.get("description") or "")[:1000],
                            canonical_url=f"https://skills.sh/{ext_id}",
                            repo_url=f"https://github.com/{gh_full}" if gh_full else src,
                            github_full_name_lower=gh_full, repo_subpath=subpath,
                            downloads=int(sk.get("installs") or sk.get("installCount") or 0),
                            is_official=bool(sk.get("official") or sk.get("curated")),
                            attributes_json=json.dumps([f"query:{q}"]),
                            updated_at=utcnow(),
                        )
                    )
                    skills_added += 1
                session.merge(BronzeFetchLog(cache_key=f"skills_sh:search:{q}", source="skills_sh", endpoint="/api/search", item_count=len(batch)))
            session.commit()
    logger.info(f"skills.sh /api/search -> +{skills_added} skill listings")
    return skills_added


@register_source(
    SourceSpec(
        name="mcpso",
        label="mcp.so Directory",
        group="directory_catalog",
        description="Tier-2 curl_cffi Chrome TLS sitemap discovery (with optional Tier-3 Camoufox fallback).",
    )
)
def sync_mcpso(*, mcpso_max_urls: int = 2000, ttl_hours: float = 24.0, force_refetch: bool = False, **_kw: object) -> int:
    added = 0
    with Session(engine) as session:
        mcpso_ckey = "mcpso:sitemap"
        if force_refetch or not is_cache_fresh(session, mcpso_ckey, ttl_hours=ttl_hours):
            try:
                xml_text = stealth_get_text("https://mcp.so/sitemap.xml")
                locs = _SITEMAP_LOC_RE.findall(xml_text)
                server_urls = [u for u in locs if "/servers/" in u or "/server/" in u]
                if not server_urls:
                    for sub_url in [u for u in locs if "server" in u.lower() and u.endswith(".xml")][:5]:
                        sub_locs = _SITEMAP_LOC_RE.findall(stealth_get_text(sub_url))
                        server_urls.extend(u for u in sub_locs if "/servers/" in u or "/server/" in u)

                if not server_urls and _clients.ENABLE_CAMOUFOX_FALLBACK:
                    pages = stealth_browser_fetch(["https://mcp.so/servers"])
                    html = pages.get("https://mcp.so/servers", "")
                    server_urls = [f"https://mcp.so{m}" for m in set(re.findall(r'href="(/server[s]?/[^"]+)"', html))]

                for surl in server_urls[:mcpso_max_urls]:
                    parts = [p for p in urlparse(surl).path.strip("/").split("/") if p]
                    if len(parts) >= 3 and parts[0] == "server":
                        srv_name = parts[1]
                        gh_full = f"{parts[2].lower()}/{parts[1].lower()}"
                        ext_id = gh_full
                    else:
                        srv_name = parts[-1] if parts else surl
                        gh_full = ""
                        ext_id = "/".join(parts[1:]).lower() if len(parts) > 1 else srv_name
                    upsert_bronze(session, "mcpso", ext_id, "https://mcp.so/sitemap.xml", {"url": surl, "slug": srv_name, "external_id": ext_id})
                    session.merge(SilverRegistryListing(source="mcpso", external_id=ext_id, listing_type="mcp_server", name=srv_name, title=srv_name, canonical_url=surl, repo_url=f"https://github.com/{gh_full}" if gh_full else "", github_full_name_lower=gh_full, updated_at=utcnow()))
                    added += 1
                if added > 0:
                    session.merge(BronzeFetchLog(cache_key=mcpso_ckey, source="mcpso", endpoint="/sitemap.xml", item_count=added))
                else:
                    logger.warning("mcp.so sitemap returned 0 server URLs; skipping TTL cache so next run retries.")
                session.commit()
            except Exception as e:
                logger.warning(f"mcp.so discovery skipped ({type(e).__name__}: {e})")
    return added


def run_mcp_registries(
    official_max_pages: int | None = 50,
    glama_max_pages: int | None = 50,
    pulsemcp_max_pages: int | None = None,
    ttl_hours: float = 24.0,
    reset_cursors: bool = False,
) -> None:
    sync_official_mcp(max_pages=official_max_pages, ttl_hours=ttl_hours, reset_cursors=reset_cursors)
    sync_glama(max_pages=glama_max_pages, ttl_hours=ttl_hours, reset_cursors=reset_cursors)
    sync_pulsemcp(max_pages=pulsemcp_max_pages, ttl_hours=ttl_hours, reset_cursors=reset_cursors)


def run_directories_and_skills(
    mcpso_max_urls: int = 2000,
    ttl_hours: float = 24.0,
    force_refetch: bool = False,
) -> None:
    a = sync_anthropic_official(ttl_hours=ttl_hours, force_refetch=force_refetch)
    o = sync_openai_official(ttl_hours=ttl_hours, force_refetch=force_refetch)
    aas = sync_agentic_awesome_skills(ttl_hours=ttl_hours, force_refetch=force_refetch)
    logger.info(f"GitHub catalogs -> Anthropic={a} | OpenAI={o} | sickn33={aas}")
    sync_skills_sh(ttl_hours=ttl_hours, force_refetch=force_refetch)
    sync_mcpso(mcpso_max_urls=mcpso_max_urls, ttl_hours=ttl_hours, force_refetch=force_refetch)

    with Session(engine) as session:
        reg_all = [r.model_dump() for r in session.exec(select(SilverRegistryListing)).all()]
        counts_df = (
            pl.DataFrame(reg_all).group_by(["source", "listing_type"]).len().sort("len", descending=True)
            if reg_all
            else pl.DataFrame(schema={"source": pl.String, "listing_type": pl.String, "len": pl.UInt32})
        )
    logger.success("All external directories synced into SilverRegistryListing:")
    print(counts_df)
