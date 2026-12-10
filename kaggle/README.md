# Kaggle Notebooks Suite — `agent-resources-db`

All four notebooks are auto-generated, AST-checked, and `nbformat` v4 validated in CI (`scripts/build_kaggle_nb.py` and `scripts/build_analytics_nb.py`).

| Notebook | Role | Runtime | Hardware / Keys | What It Covers |
| :--- | :--- | :---: | :---: | :--- |
| **[`agent-resources-pipeline.ipynb`](agent-resources-pipeline.ipynb)** | Daily Medallion ETL & Publisher | ~2–3 min | CPU · `GITHUB_TOKEN`, `GLAMA_API_KEY`, Kaggle API | 9-source ingestion, 4-stage topic pruning, Pandera DQ gates, SQLite/Parquet export, Kaggle Dataset upload & 10/10 metadata + cover-image sync |
| **[`01-ecosystem-eda-discovery.ipynb`](01-ecosystem-eda-discovery.ipynb)** | Part 1 · EDA & Discovery Atlas | ~15s | CPU · Zero keys | KPIs, Lorenz/Gini, Zipf power-law, Plotly Sunburst, Seaborn Violin/Boxen, Spearman & MWU ECDF, Hidden Gems, Rising Newcomers, Champions & MCP Powerhouses |
| **[`02-ml-networks-registries.ipynb`](02-ml-networks-registries.ipynb)** | Part 2 · ML, Networks & NLP | ~25s | CPU · Zero keys | Silhouette-tuned K-Means + PCA archetypes, 8-registry Jaccard overlap, NetworkX PageRank topic graph, Language/License heatmaps, pruning audit & TF-IDF bigrams |
| **[`03-semantic-omni-embeddings.ipynb`](03-semantic-omni-embeddings.ipynb)** | Part 3 · OSS Semantic & Omni Embeddings | ~30–60s | CPU or T4/P100 GPU · Zero keys | `BAAI/bge-small-en-v1.5` (SentenceTransformers / FastEmbed / LSA-SVD) + README & telemetry fusion, UMAP/t-SNE atlas, intra/inter-category separability, semantic search, competitor radar & opt-in CLIP/SigLIP vision hook |

## Quickstart on Kaggle

1. Attach the `wyattowalsh/agent-resources-db` Kaggle Dataset (or let `kagglehub.dataset_download` fetch it automatically).
2. Run **Part 1** for a fast visual overview (publishing any one analytics notebook publicly on Kaggle attached to the dataset completes the final **Public Notebook** item for a **10.0/10.0 Usability Score**), **Part 2** for clustering/network/registry diagnostics, and **Part 3** for zero-API-key vector search and semantic mapping.
3. Or query the Gold Parquet directly in 3 lines with Polars or DuckDB:

```python
import duckdb
duckdb.sql("SELECT full_name, primary_category, stars, ecosystem_score FROM 'gold_agent_repo_mart.parquet' ORDER BY ecosystem_score DESC LIMIT 10").show()
```

4. Sync dataset metadata + cover image on demand (without re-running ingestion) or rebuild notebooks locally after edits:

```bash
uv run agent-resources --sync-kaggle-meta
uv run python -W error scripts/build_kaggle_nb.py
uv run python -W error scripts/build_analytics_nb.py
```
