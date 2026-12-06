# agent-resources-db

Automated **Medallion Lakehouse** pipeline (Bronze → Silver → Gold) that discovers, prunes, merges, classifies, and publishes a continuously updated SQLite + Parquet catalog of **AI Agent GitHub repositories, MCP servers, skills, and plugins** via a scheduled Kaggle Notebook and public Kaggle Dataset.

## Data Sources (9 Total)

1. **GitHub Topics & Repositories** — `/search/topics` sweep + `/search/repositories` co-occurrence mining + 4-stage topic pruning funnel + Core API gap backfill + vertically partitioned README cache.
2. **Official MCP Registry** — `https://registry.modelcontextprotocol.io/v0.1/servers` (unauthenticated cursor pagination).
3. **Glama.ai MCP Directory** — `https://glama.ai/api/mcp/v1/servers` (Bearer auth, IETF rate-limit handling, `glama_url` preserved for attribution).
4. **PulseMCP Directory** — `https://api.pulsemcp.com/v0.1/servers` (`X-API-Key` auth, automatic `/v0beta/servers` fallback).
5. **Anthropic Official Directories** — `anthropics/claude-plugins-official` & `anthropics/skills`.
6. **OpenAI Official Directories** — `openai/plugins` (active) & `openai/skills` (tagged `is_deprecated=True`).
7. **skills.sh** — `https://skills.sh/api/v1/skills/curated` & `/api/v1/skills`.
8. **mcp.so** — Public XML sitemap discovery (`https://mcp.so/sitemap.xml`).
9. **Agentic Awesome Skills** — `sickn33/agentic-awesome-skills` (3,288+ `SKILL.md` playbooks via Git tree & catalog scan).

## Medallion Schema (SQLModel + Alembic + SQLite WAL)

| Layer | Tables | Purpose |
| :--- | :--- | :--- |
| **Bronze** | `bronze_source_payload`, `bronze_fetch_log` | Immutable raw JSON/XML payloads with SHA-256 change detection + resumable cursors, ETags, and `404` skip cache. |
| **Silver** | `silver_topic`, `silver_repo`, `silver_repo_readme`, `silver_repo_topic`, `silver_registry_listing` | Cleaned 3NF entities, vertically partitioned READMEs, and a single unified schema across all external directories. |
| **Gold** | `gold_agent_repo_mart` (+ Parquet/CSV marts) | Analysis-ready denormalized marts with cross-registry consensus, auto-taxonomy, velocity/freshness, and `ecosystem_score`. |

## Setup & Scheduled Automation (GitHub Actions → Kaggle)

1. **Kaggle Notebook Secrets** (in Kaggle Notebook → *Add-ons* → *Secrets*):
   - `GITHUB_TOKEN` (public read-only PAT)
   - `GLAMA_API_KEY` (from `glama.ai`)
   - `PULSEMCP_API_KEY` (optional `PULSEMCP_TENANT_ID`; falls back to `v0beta` if omitted)
   - `SKILLS_SH_TOKEN` (optional Bearer/OIDC token)
2. **GitHub Actions Secret** (in Repo Settings → *Secrets and variables* → *Actions*):
   - `KAGGLE_API_TOKEN` (`KGAT_...` from Kaggle Settings → API → *Generate New Token*; or legacy `KAGGLE_USERNAME` + `KAGGLE_KEY`)
3. **Link Kaggle Dataset to Notebook Output**:
   - After the first Kaggle run completes, click **New Dataset** from the notebook's Output tab (or attach `wyattowalsh/agent-resources-db` in `kaggle/kernel-metadata.json` under `dataset_sources` to enable incremental SQLite DB resumption across daily cron runs).

## Attribution & Licensing

- Pipeline code is released under the **MIT License**.
- MCP directory data includes records from [Glama](https://glama.ai). Any public view displaying Glama records must credit Glama and link each record to its `glama_url` (preserved in `silver_registry_listing.canonical_url` and `gold_agent_repo_mart.glama_urls`).
