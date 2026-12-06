# agent-resources-db

Automated **Medallion Lakehouse** pipeline (Bronze → Silver → Gold) that discovers, prunes, merges, classifies, and publishes a continuously updated SQLite + Parquet catalog of **AI Agent GitHub repositories, MCP servers, skills, and plugins** as a **first-class Kaggle Notebook linked to GitHub** with a **scheduled Kaggle Dataset**.

## Only 2 Secrets Required

Most sources are **100% credential-free** (`Official MCP Registry`, `PulseMCP /v0beta`, `skills.sh /api/search`, `mcp.so`, plus public GitHub catalogs). You only need 2 secrets in **Kaggle Notebook → Add-ons → Secrets**:
- `GITHUB_TOKEN` (public read-only PAT — lifts GitHub Search from 10 to 30 req/min & Core from 60 to 5,000 req/hr)
- `GLAMA_API_KEY` (from `glama.ai`)

## Tiered Fetching Strategy (Fast → Stealth)

1. **Tier 1 (`httpx`):** Public JSON REST APIs (`skills.sh/api/search`, `api.pulsemcp.com/v0beta/servers`, `registry.modelcontextprotocol.io/v0.1/servers`, `glama.ai/api/mcp/v1/servers`, GitHub REST/Raw APIs).
2. **Tier 2 (`curl_cffi`):** Browser TLS/HTTP2 impersonation (`impersonate="chrome"`) for `mcp.so` sitemap/HTML — ~100× faster than a browser with zero binary download.
3. **Tier 3 (Optional `crawlee[playwright]` + `camoufox`):** Anti-detect Firefox browser fallback behind `ENABLE_CAMOUFOX_FALLBACK = True` for JS/Cloudflare-gated pages.

## First-Class Kaggle Setup (Linked to GitHub)

1. Open [kaggle.com/code](https://www.kaggle.com/code) → **New Notebook** → **File → Import Notebook → GitHub** → `wyattowalsh/agent-resources-db` → `kaggle/agent-resources-pipeline.ipynb`.
2. Click **File → Link to GitHub**, turn **Internet** on, and enable `GITHUB_TOKEN` + `GLAMA_API_KEY` under **Add-ons → Secrets**.
3. Click **Save & Run All (Commit)**, then create the Kaggle Dataset (`agent-resources-db`) from the **Output** tab and attach it back as an **Input** for incremental SQLite DB resumption.
4. Set Kaggle's native **Schedule** to **Daily** (TTL cache refreshes registries every 24h, GitHub topics every 7d, and 404/README caches every 30d).

## Attribution & Licensing

- Pipeline code is released under the **MIT License**.
- MCP directory data includes records from [Glama](https://glama.ai). Any public view displaying Glama records must credit Glama and link each record to its `glama_url` (preserved in `silver_registry_listing.canonical_url` and `gold_agent_repo_mart.glama_urls`).
