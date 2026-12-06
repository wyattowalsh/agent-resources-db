"""Ingests 8 external directories into Bronze + unified SilverRegistryListing."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx
import polars as pl
from sqlmodel import Session, select
from tqdm.auto import tqdm

from .clients import (
    GLAMA_API_KEY,
    PULSEMCP_API_KEY,
    gh_get,
    gh_get_raw,
    glama_get,
    logger,
    official_mcp_get,
    payload_sha256,
    pulsemcp_get,
    raw_text_get,
    skills_sh_get,
    utcnow,
)
from .models import BronzeFetchLog, SilverRegistryListing, engine, is_cache_fresh, parse_github_repo_url, upsert_bronze

_SITEMAP_LOC_RE = re.compile(r"<loc>\s*([^<\s]+)\s*</loc>", re.IGNORECASE)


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


def _upsert_mcp_v01_item(session: Session, source: str, endpoint: str, item: dict, is_official_reg: bool = False) -> None:
    srv = item.get("server") if isinstance(item.get("server"), dict) else item
    meta = item.get("_meta") if isinstance(item.get("_meta"), dict) else {}
    flat = _extract_meta(meta)
    name = str(srv.get("name") or "")
    version = str(srv.get("version") or "")
    ext_id = str(srv.get("id") or flat.get("id") or f"{name}@{version}".strip("@") or payload_sha256(item)[:16])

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


def run_mcp_registries(
    official_max_pages: int | None = 50,
    glama_max_pages: int | None = 50,
    pulsemcp_max_pages: int | None = 50,
    ttl_hours: float = 24.0,
    reset_cursors: bool = False,
) -> None:
    with Session(engine) as session:
        # 1) Official MCP Registry
        ckey = "official_mcp:v0.1/servers:cursor"
        should_run, cursor = _should_sync_cursor(session, ckey, ttl_hours, reset_cursors)
        if should_run:
            pages = 0
            pbar = tqdm(total=official_max_pages, desc="Official MCP Registry", unit="page")
            try:
                while official_max_pages is None or pages < official_max_pages:
                    params = {"limit": 100}
                    if cursor:
                        params["cursor"] = cursor
                    data = official_mcp_get("/v0.1/servers", params=params)
                    items = data.get("servers") or []
                    for it in items:
                        _upsert_mcp_v01_item(session, "official_mcp", "/v0.1/servers", it, is_official_reg=True)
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

        # 2) Glama.ai
        if GLAMA_API_KEY:
            ckey = "glama:v1/servers:cursor"
            should_run, cursor = _should_sync_cursor(session, ckey, ttl_hours, reset_cursors)
            if should_run:
                pages = 0
                pbar = tqdm(total=glama_max_pages, desc="Glama.ai /v1/servers", unit="page")
                try:
                    while glama_max_pages is None or pages < glama_max_pages:
                        params = {"first": 100}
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
                            session.merge(
                                SilverRegistryListing(
                                    source="glama", external_id=ext_id, listing_type="mcp_server",
                                    name=str(srv.get("name") or ""), title=str(srv.get("name") or ""),
                                    description=str(srv.get("description") or "")[:1000],
                                    canonical_url=str(srv.get("url") or ""), repo_url=str(repo_url or ""),
                                    github_full_name_lower=gh_full, repo_subpath=subpath,
                                    tools_count=len(tools) if isinstance(tools, list) else 0,
                                    is_official=any("official" in a.lower() for a in norm_attrs),
                                    attributes_json=json.dumps(norm_attrs), updated_at=utcnow(),
                                )
                            )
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
        else:
            logger.warning("Skipping Glama.ai (GLAMA_API_KEY not set).")

        # 3) PulseMCP (v0.1 + automatic v0beta fallback)
        use_v01 = bool(PULSEMCP_API_KEY)
        if use_v01:
            try:
                pulsemcp_get("/v0.1/servers", params={"limit": 1})
            except httpx.HTTPStatusError:
                use_v01 = False
        api_ver = "v0.1" if use_v01 else "v0beta"
        ckey = f"pulsemcp:{api_ver}/servers:cursor"
        should_run, cursor = _should_sync_cursor(session, ckey, ttl_hours, reset_cursors)
        if should_run:
            pages = 0
            pbar = tqdm(total=pulsemcp_max_pages, desc=f"PulseMCP /{api_ver}", unit="page")
            try:
                while pulsemcp_max_pages is None or pages < pulsemcp_max_pages:
                    if use_v01:
                        params = {"limit": 100}
                        if cursor:
                            params["cursor"] = cursor
                        data = pulsemcp_get("/v0.1/servers", params=params)
                        items = data.get("servers") or []
                        next_cur = str((data.get("metadata") or {}).get("nextCursor") or "")
                        has_next = bool(next_cur) and len(items) > 0
                    else:
                        offset = int(cursor) if cursor.isdigit() else 0
                        data = pulsemcp_get("/v0beta/servers", params={"count_per_page": 100, "offset": offset})
                        items = data.get("servers") or []
                        has_next = bool(data.get("next")) and len(items) > 0
                        next_cur = str(offset + len(items)) if has_next else ""
                    for it in items:
                        _upsert_mcp_v01_item(session, "pulsemcp", f"/{api_ver}/servers", it, is_official_reg=False)
                    session.merge(BronzeFetchLog(cache_key=ckey, source="pulsemcp", endpoint=f"/{api_ver}/servers", item_count=len(items), incomplete_results=has_next, next_cursor=next_cur))
                    session.commit()
                    pages += 1
                    pbar.update(1)
                    if not has_next or not items:
                        break
                    cursor = next_cur
                    time.sleep(0.15)
            finally:
                pbar.close()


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
            session.merge(
                SilverRegistryListing(
                    source=source_name, external_id=ext_id, listing_type=listing_type,
                    name=slug, title=str(entry.get("displayName") or entry.get("title") or slug),
                    version=str(entry.get("version") or ""),
                    description=str(entry.get("description") or "")[:1000],
                    canonical_url=f"https://github.com/{owner_repo}/tree/main/{subpath}".rstrip("/"),
                    repo_url=repo_url, github_full_name_lower=gh_full or owner_repo.lower(),
                    repo_subpath=subpath or parsed_sub,
                    is_official=is_official, is_deprecated=is_deprecated,
                    attributes_json=json.dumps([mpath, "deprecated_catalog"] if is_deprecated else [mpath]),
                    updated_at=utcnow(),
                )
            )
            added += 1

    try:
        tree = gh_get(f"/repos/{owner_repo}/git/trees/HEAD", params={"recursive": 1}).get("tree", [])
        for node in tree:
            p = node.get("path", "")
            if p.endswith("SKILL.md") or p.endswith("plugin.json"):
                folder = str(Path(p).parent)
                if folder.endswith((".claude-plugin", ".codex-plugin")):
                    folder = str(Path(folder).parent)
                slug = Path(folder).name or owner_repo.split("/")[-1]
                ext_id = f"{owner_repo}:{folder}"
                upsert_bronze(session, source_name, ext_id, f"github_tree:{owner_repo}", {"path": p, "sha": node.get("sha")})
                session.merge(
                    SilverRegistryListing(
                        source=source_name, external_id=ext_id,
                        listing_type="skill" if p.endswith("SKILL.md") else "plugin",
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
    time.sleep(0.25)
    return added


def run_directories_and_skills(
    skills_sh_max_pages: int = 20,
    mcpso_max_urls: int = 2000,
    ttl_hours: float = 24.0,
    force_refetch: bool = False,
) -> None:
    with Session(engine) as session:
        # 4) Anthropic Official
        a1 = _ingest_github_catalog(session, "anthropic_official", "anthropics/claude-plugins-official", [".claude-plugin/marketplace.json"], "plugin", True, False, ttl_hours, force_refetch)
        a2 = _ingest_github_catalog(session, "anthropic_official", "anthropics/skills", [".claude-plugin/marketplace.json"], "skill", True, False, ttl_hours, force_refetch)

        # 5) OpenAI Official (active openai/plugins + deprecated openai/skills)
        o1 = _ingest_github_catalog(session, "openai_official", "openai/plugins", [".agents/plugins/marketplace.json", ".agents/plugins/api_marketplace.json"], "plugin", True, False, ttl_hours, force_refetch)
        o2 = _ingest_github_catalog(session, "openai_official", "openai/skills", [], "skill", True, True, ttl_hours, force_refetch)

        # 6) sickn33/agentic-awesome-skills (3,288+ reusable SKILL.md playbooks)
        aas = _ingest_github_catalog(
            session, "agentic_awesome_skills", "sickn33/agentic-awesome-skills",
            ["skills_index.json", "catalog.json", ".claude-plugin/marketplace.json"],
            "skill", False, False, ttl_hours, force_refetch,
        )
        logger.info(f"GitHub catalogs -> Anthropic={a1+a2} | OpenAI={o1+o2} | sickn33/agentic-awesome-skills={aas}")

        # 7) skills.sh (Curated Official + Leaderboard)
        for ep_key, ep_path, is_curated in [("skills_sh:curated", "/api/v1/skills/curated", True), ("skills_sh:leaderboard", "/api/v1/skills", False)]:
            if not force_refetch and is_cache_fresh(session, ep_key, ttl_hours=ttl_hours):
                continue
            try:
                flat_skills = []
                if is_curated:
                    payload = skills_sh_get(ep_path)
                    raw_list = payload if isinstance(payload, list) else (payload.get("skills") or payload.get("owners") or [])
                    for obj in raw_list:
                        if isinstance(obj, dict) and isinstance(obj.get("skills"), list):
                            flat_skills.extend(obj["skills"])
                        elif isinstance(obj, dict):
                            flat_skills.append(obj)
                else:
                    for page in range(1, skills_sh_max_pages + 1):
                        payload = skills_sh_get(ep_path, params={"page": page, "limit": 100})
                        batch = payload if isinstance(payload, list) else (payload.get("skills") or payload.get("items") or [])
                        if not batch:
                            break
                        flat_skills.extend(batch)
                        if len(batch) < 100:
                            break
                        time.sleep(0.15)
                for sk in flat_skills:
                    src = str(sk.get("source") or sk.get("topSource") or "")
                    sk_name = str(sk.get("name") or sk.get("skillId") or sk.get("id") or "")
                    ext_id = f"{src}/{sk_name}".strip("/") or payload_sha256(sk)[:16]
                    upsert_bronze(session, "skills_sh", ext_id, ep_path, sk)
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
                            is_official=is_curated or bool(sk.get("official") or sk.get("curated")),
                            attributes_json=json.dumps(["curated"] if is_curated else ["leaderboard"]),
                            updated_at=utcnow(),
                        )
                    )
                session.merge(BronzeFetchLog(cache_key=ep_key, source="skills_sh", endpoint=ep_path, item_count=len(flat_skills)))
                session.commit()
            except Exception as e:
                logger.warning(f"skills.sh {ep_path} skipped ({type(e).__name__}: {e})")

        # 8) mcp.so XML Sitemap Discovery (regex-safe, zero XXE surface)
        mcpso_ckey = "mcpso:sitemap"
        if force_refetch or not is_cache_fresh(session, mcpso_ckey, ttl_hours=ttl_hours):
            try:
                locs = _SITEMAP_LOC_RE.findall(raw_text_get("https://mcp.so/sitemap.xml"))
                server_urls = [u for u in locs if "/servers/" in u or "/server/" in u]
                if not server_urls:
                    for sub_url in [u for u in locs if "server" in u.lower() and u.endswith(".xml")][:5]:
                        sub_locs = _SITEMAP_LOC_RE.findall(raw_text_get(sub_url))
                        server_urls.extend(u for u in sub_locs if "/servers/" in u or "/server/" in u)
                for surl in server_urls[:mcpso_max_urls]:
                    parts = [p for p in urlparse(surl).path.strip("/").split("/") if p]
                    slug = parts[-1] if parts else surl
                    gh_full = f"{parts[2].lower()}/{parts[1].lower()}" if len(parts) >= 3 and parts[0] == "server" else ""
                    upsert_bronze(session, "mcpso", slug, "https://mcp.so/sitemap.xml", {"url": surl, "slug": slug})
                    session.merge(SilverRegistryListing(source="mcpso", external_id=slug, listing_type="mcp_server", name=slug, title=slug, canonical_url=surl, repo_url=f"https://github.com/{gh_full}" if gh_full else "", github_full_name_lower=gh_full, updated_at=utcnow()))
                session.merge(BronzeFetchLog(cache_key=mcpso_ckey, source="mcpso", endpoint="/sitemap.xml", item_count=min(len(server_urls), mcpso_max_urls)))
                session.commit()
            except Exception as e:
                logger.warning(f"mcp.so sitemap skipped ({type(e).__name__}: {e})")

        counts_df = pl.DataFrame([r.model_dump() for r in session.exec(select(SilverRegistryListing)).all()]).group_by(["source", "listing_type"]).len().sort("len", descending=True)
    logger.success("All external directories synced into SilverRegistryListing:")
    print(counts_df)
