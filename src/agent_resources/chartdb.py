"""Unified SQLite schema introspection & ERD export for DBML 2.0, ChartDB, tbls, and Liam ERD."""
from __future__ import annotations

import html
import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any

from sqlmodel import SQLModel

from .clients import DB_PATH, KAGGLE_DATASET_SLUG, WORK_DIR

_INTERNAL_TABLES = frozenset({"alembic_version"})

# Logical cross-layer lineage relations that SQLite cannot enforce as physical FKs
# (e.g. non-GitHub listings have github_full_name_lower == '').
_LOGICAL_RELATIONS: tuple[dict[str, Any], ...] = (
    {
        "table": "silver_registry_listing",
        "columns": ["github_full_name_lower"],
        "cardinality": "zero_or_more",
        "parent_table": "silver_repo",
        "parent_columns": ["full_name_lower"],
        "parent_cardinality": "zero_or_one",
        "def": "Logical join on canonical lowercase owner/repo (empty for non-GitHub listings)",
        "virtual": True,
    },
    {
        "table": "silver_registry_listing",
        "columns": ["source", "external_id"],
        "cardinality": "zero_or_one",
        "parent_table": "bronze_source_payload",
        "parent_columns": ["source", "external_id"],
        "parent_cardinality": "exactly_one",
        "def": "Bronze-to-Silver lineage from immutable SHA-256 raw payload",
        "virtual": True,
    },
)

LIAM_ERD_URL = f"https://liambx.com/erd/p/github.com/{KAGGLE_DATASET_SLUG}/blob/main/docs/schema/schema.json"

_VIEW_DESCRIPTIONS: dict[str, str] = {
    "v_top_agent_repos": "Top active non-fork AI agent repositories ranked by 7-factor composite ecosystem_score.",
    "v_trending_repos": "Active (90d) repositories with >=50 stars ranked by Bayesian-damped star velocity.",
    "v_category_summary": "Per-category repository counts, official listings, active 90d counts, and star/download totals.",
    "v_source_coverage": "External directory listing volume, unique GitHub repos, official counts, and downloads by source.",
    "v_glama_attribution": "Glama-matched Gold repositories with canonical glama_urls preserved for API attribution.",
    "v_repos_with_readmes": "Gold repositories joined with cached README markdown text for RAG and LLM indexing.",
    "v_pipeline_health": "Last 30 pipeline execution telemetry records (duration, status, DQ pass/fail, counts).",
    "v_daily_ecosystem_trend": "Daily macro ecosystem rollups ordered by UTC snapshot_date descending.",
    "v_repo_momentum": "Trailing up-to-7-day star, download, rank, and ecosystem_score deltas per repository.",
    "v_hidden_gems": "Active licensed mid-size repos (50-5,000 stars) ranked by composite gem_score (velocity, fork ratio, validation).",
    "v_rising_stars": "Breakout active newcomers created within the last 180 days (>=50 stars) ranked by star velocity.",
    "v_category_champions": "Top 3 repositories per primary_category ranked by ecosystem_score via window function.",
    "v_mcp_powerhouses": "Production MCP servers ranked by introspected tool count, remote endpoints, registry breadth, and stars.",
}


def _base_type(col_type: str) -> str:
    low = (col_type or "text").strip().lower()
    paren = low.find("(")
    return low[:paren].strip() if paren > 0 else (low or "text")


def _medallion_layer(table_name: str) -> str:
    if table_name.startswith("bronze_"):
        return "Bronze"
    if table_name.startswith("silver_"):
        return "Silver"
    if table_name.startswith("gold_"):
        return "Gold"
    return "Meta"


def _collect_model_docs() -> tuple[dict[str, str], dict[tuple[str, str], str]]:
    """Harvest table docstrings and column Field(description=...) metadata from SQLModel classes."""
    from . import models as _models  # noqa: F401 — ensure all SQLModel subclasses are registered

    table_docs: dict[str, str] = {}
    col_docs: dict[tuple[str, str], str] = {}

    def _walk(cls: type) -> None:
        for sub in cls.__subclasses__():
            tname = getattr(sub, "__tablename__", None)
            if isinstance(tname, str) and tname:
                if sub.__doc__:
                    table_docs[tname] = " ".join(sub.__doc__.strip().split())
                for fname, finfo in getattr(sub, "model_fields", {}).items():
                    desc = getattr(finfo, "description", None)
                    if desc:
                        col_docs[(tname, fname)] = " ".join(str(desc).strip().split())
            _walk(sub)

    _walk(SQLModel)
    return table_docs, col_docs


def _escape_dbml_note(text_val: str) -> str:
    return text_val.replace("\\", "\\\\").replace("'", "\\'")


def introspect_sqlite_for_chartdb(db_path: Path | None = None, *, include_internal: bool = False) -> dict[str, Any]:
    """Introspect a SQLite database into the exact ChartDB SQLite JSON import schema."""
    path = db_path or DB_PATH
    table_docs, _col_docs = _collect_model_docs()
    fk_info: list[dict[str, Any]] = []
    pk_info: list[dict[str, Any]] = []
    columns: list[dict[str, Any]] = []
    indexes: list[dict[str, Any]] = []
    tables: list[dict[str, Any]] = []
    views: list[dict[str, Any]] = []

    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
        sqlite_ver = str(conn.execute("SELECT sqlite_version()").fetchone()[0])
        tbl_names = [
            str(r[0])
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
            if include_internal or str(r[0]) not in _INTERNAL_TABLES
        ]

        for tname in tbl_names:
            row_count = int(conn.execute(f'SELECT COUNT(*) FROM "{tname}"').fetchone()[0])
            tables.append(
                {
                    "schema": "",
                    "table": tname,
                    "rows": row_count,
                    "type": "BASE TABLE",
                    "comment": table_docs.get(tname, ""),
                }
            )

            pks: list[tuple[int, str]] = []
            for cid, cname, ctype, notnull, dflt, pk in conn.execute(f'PRAGMA table_info("{tname}")').fetchall():
                c_name = str(cname)
                c_type = str(ctype or "TEXT")
                if int(pk) > 0:
                    pks.append((int(pk), c_name))
                columns.append(
                    {
                        "schema": "",
                        "table": tname,
                        "name": c_name,
                        "type": _base_type(c_type),
                        "ordinal_position": int(cid),
                        "nullable": "true" if int(notnull) == 0 else "false",
                        "collation": "",
                        "character_maximum_length": "null",
                        "precision": "null",
                        "default": "" if dflt is None else str(dflt),
                    }
                )
            if pks:
                pk_cols = [c for _, c in sorted(pks)]
                pk_joined = ",".join(pk_cols)
                pk_info.append(
                    {
                        "schema": "",
                        "table": tname,
                        "field_count": len(pk_cols),
                        "column": pk_joined,
                        "pk_def": f"PRIMARY KEY ({pk_joined})",
                    }
                )

            for _fid, _seq, ref_table, from_col, to_col, on_upd, on_del, _match in sorted(
                conn.execute(f'PRAGMA foreign_key_list("{tname}")').fetchall(),
                key=lambda r: (str(r[2]), str(r[3]), str(r[4])),
            ):
                fk_info.append(
                    {
                        "schema": "",
                        "table": tname,
                        "column": str(from_col),
                        "foreign_key_name": f"fk_{tname}_{from_col}_{ref_table}_{to_col}",
                        "reference_schema": "",
                        "reference_table": str(ref_table),
                        "reference_column": str(to_col),
                        "fk_def": f"FOREIGN KEY ({from_col}) REFERENCES {ref_table}({to_col}) ON UPDATE {on_upd} ON DELETE {on_del}",
                    }
                )

            for _iseq, idx_name, is_unique, _origin, _partial in sorted(
                conn.execute(f'PRAGMA index_list("{tname}")').fetchall(),
                key=lambda r: str(r[1]),
            ):
                idx_cols = sorted(
                    conn.execute(f'PRAGMA index_info("{idx_name}")').fetchall(),
                    key=lambda r: int(r[0]),
                )
                for seqno, _cid, col_name in idx_cols:
                    if col_name is None:
                        continue
                    indexes.append(
                        {
                            "schema": "",
                            "table": tname,
                            "name": str(idx_name),
                            "column": str(col_name),
                            "index_type": "UNIQUE" if int(is_unique) else "INDEX",
                            "cardinality": 0,
                            "size": 0,
                            "unique": bool(is_unique),
                            "column_position": int(seqno) + 1,
                        }
                    )

        for vname, vsql in conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='view' ORDER BY name"
        ).fetchall():
            views.append({"schema": "", "view_name": str(vname), "view_definition": str(vsql or "")})

    return {
        "fk_info": fk_info,
        "pk_info": pk_info,
        "columns": columns,
        "indexes": indexes,
        "tables": tables,
        "views": views,
        "database_name": path.stem,
        "version": sqlite_ver,
    }


def introspect_sqlite_for_tbls(db_path: Path | None = None, *, include_internal: bool = False) -> dict[str, Any]:
    """Introspect a SQLite database into k1LoW/tbls schema.json format (also consumed by Liam ERD)."""
    path = db_path or DB_PATH
    table_docs, col_docs = _collect_model_docs()
    tbls_tables: list[dict[str, Any]] = []
    relations: list[dict[str, Any]] = []

    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
        sqlite_ver = str(conn.execute("SELECT sqlite_version()").fetchone()[0])
        tbl_rows = conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        table_names_present = {str(r[0]) for r in tbl_rows}

        for raw_name, create_sql in tbl_rows:
            tname = str(raw_name)
            if not include_internal and tname in _INTERNAL_TABLES:
                continue

            cols: list[dict[str, Any]] = []
            pks: list[tuple[int, str]] = []
            for _cid, cname, ctype, notnull, dflt, pk in conn.execute(f'PRAGMA table_info("{tname}")').fetchall():
                c_name = str(cname)
                c_type = str(ctype or "TEXT")
                if int(pk) > 0:
                    pks.append((int(pk), c_name))
                cols.append(
                    {
                        "name": c_name,
                        "type": c_type,
                        "nullable": int(notnull) == 0,
                        "default": None if dflt is None else str(dflt),
                        "comment": col_docs.get((tname, c_name), ""),
                    }
                )

            pk_cols = [c for _, c in sorted(pks)]
            constraints: list[dict[str, Any]] = []
            if pk_cols:
                constraints.append(
                    {
                        "name": f"pk_{tname}",
                        "type": "PRIMARY KEY",
                        "def": f"PRIMARY KEY ({', '.join(pk_cols)})",
                        "table": tname,
                        "referenced_table": None,
                        "columns": pk_cols,
                        "referenced_columns": [],
                        "comment": "",
                    }
                )

            idx_list: list[dict[str, Any]] = []
            for _iseq, idx_name, is_unique, origin, _partial in sorted(
                conn.execute(f'PRAGMA index_list("{tname}")').fetchall(),
                key=lambda r: str(r[1]),
            ):
                iname = str(idx_name)
                icols = [
                    str(r[2])
                    for r in sorted(conn.execute(f'PRAGMA index_info("{iname}")').fetchall(), key=lambda r: int(r[0]))
                    if r[2] is not None
                ]
                if not icols:
                    continue
                uniq_kw = "UNIQUE " if int(is_unique) else ""
                idx_def = f"CREATE {uniq_kw}INDEX {iname} ON {tname} ({', '.join(icols)})"
                idx_list.append({"name": iname, "def": idx_def, "table": tname, "columns": icols, "comment": ""})
                if int(is_unique) and str(origin) != "pk":
                    constraints.append(
                        {
                            "name": iname,
                            "type": "UNIQUE",
                            "def": f"UNIQUE ({', '.join(icols)})",
                            "table": tname,
                            "referenced_table": None,
                            "columns": icols,
                            "referenced_columns": [],
                            "comment": "",
                        }
                    )

            for _fid, _seq, ref_table, from_col, to_col, on_upd, on_del, _match in sorted(
                conn.execute(f'PRAGMA foreign_key_list("{tname}")').fetchall(),
                key=lambda r: (str(r[2]), str(r[3]), str(r[4])),
            ):
                ref_t, f_col, t_col = str(ref_table), str(from_col), str(to_col)
                fk_name = f"fk_{tname}_{f_col}_{ref_t}_{t_col}"
                fk_def = f"FOREIGN KEY ({f_col}) REFERENCES {ref_t} ({t_col}) ON UPDATE {on_upd} ON DELETE {on_del}"
                constraints.append(
                    {
                        "name": fk_name,
                        "type": "FOREIGN KEY",
                        "def": fk_def,
                        "table": tname,
                        "referenced_table": ref_t,
                        "columns": [f_col],
                        "referenced_columns": [t_col],
                        "comment": "",
                    }
                )
                is_one_to_one = pk_cols == [f_col]
                relations.append(
                    {
                        "table": tname,
                        "columns": [f_col],
                        "cardinality": "zero_or_one" if is_one_to_one else "zero_or_more",
                        "parent_table": ref_t,
                        "parent_columns": [t_col],
                        "parent_cardinality": "exactly_one",
                        "def": fk_def,
                        "virtual": False,
                    }
                )

            tbls_tables.append(
                {
                    "name": tname,
                    "type": "TABLE",
                    "comment": table_docs.get(tname, ""),
                    "columns": cols,
                    "indexes": idx_list,
                    "constraints": constraints,
                    "triggers": [],
                    "def": str(create_sql or ""),
                }
            )

        for vname, vsql in conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='view' ORDER BY name"
        ).fetchall():
            v_cols = [
                {
                    "name": str(cname),
                    "type": str(ctype or "TEXT"),
                    "nullable": True,
                    "default": None,
                    "comment": "",
                }
                for _cid, cname, ctype, _nn, _dflt, _pk in conn.execute(f'PRAGMA table_info("{vname}")').fetchall()
            ]
            tbls_tables.append(
                {
                    "name": str(vname),
                    "type": "VIEW",
                    "comment": _VIEW_DESCRIPTIONS.get(str(vname), "Analytical Gold/Silver SQL view"),
                    "columns": v_cols,
                    "indexes": [],
                    "constraints": [],
                    "triggers": [],
                    "def": str(vsql or ""),
                }
            )

    # Append virtual Medallion lineage relations when both endpoint tables exist
    for vrel in _LOGICAL_RELATIONS:
        if vrel["table"] in table_names_present and vrel["parent_table"] in table_names_present:
            relations.append(dict(vrel))

    relations.sort(key=lambda r: (str(r["table"]), str(r["parent_table"]), str(r["def"])))

    return {
        "name": path.stem,
        "desc": "AI Agent Resources DB — Medallion Lakehouse (Bronze / Silver / Gold) SQLite schema",
        "tables": tbls_tables,
        "relations": relations,
        "functions": [],
        "driver": {
            "name": "sqlite",
            "database_version": sqlite_ver,
            "meta": {"current_schema": "main"},
        },
    }


def generate_dbml(schema: dict[str, Any]) -> str:
    """Convert a ChartDB schema dict into rich DBML 2.0 (Project, Notes, Indexes, TableGroups, Refs)."""
    table_docs, col_docs = _collect_model_docs()
    pks_by_table: dict[str, list[str]] = {
        str(p["table"]): [c.strip() for c in str(p["column"]).split(",") if c.strip()]
        for p in schema.get("pk_info", [])
    }
    cols_by_table: dict[str, list[dict[str, Any]]] = {}
    for col in schema.get("columns", []):
        cols_by_table.setdefault(str(col["table"]), []).append(col)

    idx_by_table: dict[str, dict[str, tuple[bool, list[str]]]] = {}
    for idx in schema.get("indexes", []):
        tname = str(idx["table"])
        iname = str(idx["name"])
        if iname.startswith("sqlite_autoindex_"):
            continue
        is_u, cols_acc = idx_by_table.setdefault(tname, {}).setdefault(iname, (bool(idx.get("unique")), []))
        idx_by_table[tname][iname] = (is_u or bool(idx.get("unique")), [*cols_acc, str(idx["column"])])

    db_name = str(schema.get("database_name", "agent_resources_medallion"))
    lines: list[str] = [
        f"// DBML 2.0 Schema for {db_name} (SQLite {schema.get('version', '')})",
        "// Compatible with ChartDB (https://github.com/chartdb/chartdb) & dbdiagram.io (https://dbdiagram.io)",
        "",
        f"Project {db_name} {{",
        "  database_type: 'SQLite'",
        "  Note: '''",
        "    AI Agent Resources DB — Medallion Lakehouse (Bronze / Silver / Gold).",
        "    Auto-generated from SQLite + SQLModel metadata with zero manual drift.",
        "  '''",
        "}",
        "",
    ]

    groups: dict[str, list[str]] = {"Bronze": [], "Silver": [], "Gold": []}
    present_tables: set[str] = set()

    for tbl in schema.get("tables", []):
        tname = str(tbl["table"])
        present_tables.add(tname)
        layer = _medallion_layer(tname)
        if layer in groups:
            groups[layer].append(tname)
        pk_list = pks_by_table.get(tname, [])
        pk_set = set(pk_list)
        lines.append(f"Table {tname} {{")
        for col in sorted(cols_by_table.get(tname, []), key=lambda c: int(c.get("ordinal_position", 0))):
            cname = str(col["name"])
            ctype = str(col["type"] or "text")
            attrs: list[str] = []
            if cname in pk_set:
                attrs.append("pk")
            if str(col.get("nullable", "true")).lower() == "false":
                attrs.append("not null")
            cdoc = col_docs.get((tname, cname), "")
            if cdoc:
                attrs.append(f"note: '{_escape_dbml_note(cdoc)}'")
            attr_str = f" [{', '.join(attrs)}]" if attrs else ""
            lines.append(f"  {cname} {ctype}{attr_str}")

        t_indexes = idx_by_table.get(tname, {})
        if t_indexes:
            lines.append("")
            lines.append("  indexes {")
            for iname, (is_u, icols) in sorted(t_indexes.items()):
                col_expr = icols[0] if len(icols) == 1 else f"({', '.join(icols)})"
                opts = [f"name: '{iname}'"]
                if is_u:
                    opts.insert(0, "unique")
                lines.append(f"    {col_expr} [{', '.join(opts)}]")
            lines.append("  }")

        tdoc = str(tbl.get("comment") or table_docs.get(tname, ""))
        if tdoc:
            lines.append(f"  Note: '{_escape_dbml_note(tdoc)}'")
        lines.append("}")
        lines.append("")

    group_colors = {"Bronze": "#d97706", "Silver": "#0284c7", "Gold": "#059669"}
    for layer_name in ("Bronze", "Silver", "Gold"):
        members = groups[layer_name]
        if members:
            lines.append(f"TableGroup {layer_name.lower()}_layer [color: {group_colors[layer_name]}] {{")
            for m in members:
                lines.append(f"  {m}")
            lines.append("}")
            lines.append("")

    for fk in schema.get("fk_info", []):
        tname = str(fk["table"])
        col_name = str(fk["column"])
        op = "-" if pks_by_table.get(tname) == [col_name] else ">"
        lines.append(f"Ref: {tname}.{col_name} {op} {fk['reference_table']}.{fk['reference_column']}")

    for vrel in _LOGICAL_RELATIONS:
        if vrel["table"] in present_tables and vrel["parent_table"] in present_tables:
            left_cols = vrel["columns"]
            right_cols = vrel["parent_columns"]
            left_expr = left_cols[0] if len(left_cols) == 1 else f"({', '.join(left_cols)})"
            right_expr = right_cols[0] if len(right_cols) == 1 else f"({', '.join(right_cols)})"
            op = "-" if vrel["cardinality"] == "zero_or_one" else ">"
            lines.append(
                f"Ref: {vrel['table']}.{left_expr} {op} {vrel['parent_table']}.{right_expr} "
                f"[note: '{_escape_dbml_note(str(vrel['def']))}']"
            )

    return "\n".join(lines).rstrip() + "\n"


def export_schema_artifacts(
    db_path: Path | None = None,
    work_dir: Path | None = None,
    *,
    write_canonical_tbls_name: bool = False,
) -> dict[str, Any]:
    """Export ChartDB JSON, tbls/Liam ERD JSON, and DBML 2.0 into work_dir and return metadata."""
    dst_dir = work_dir or WORK_DIR
    dst_dir.mkdir(parents=True, exist_ok=True)
    chartdb_schema = introspect_sqlite_for_chartdb(db_path=db_path)
    tbls_schema = introspect_sqlite_for_tbls(db_path=db_path)
    dbml_text = generate_dbml(chartdb_schema)

    chartdb_path = dst_dir / "chartdb_schema.json"
    tbls_path = dst_dir / ("schema.json" if write_canonical_tbls_name else "tbls_schema.json")
    dbml_path = dst_dir / "schema.dbml"

    chartdb_path.write_text(json.dumps(chartdb_schema, indent=2) + "\n", encoding="utf-8")
    tbls_path.write_text(json.dumps(tbls_schema, indent=2) + "\n", encoding="utf-8")
    dbml_path.write_text(dbml_text, encoding="utf-8")

    return {
        "chartdb_json": chartdb_path,
        "tbls_json": tbls_path,
        "dbml": dbml_path,
        "chartdb_schema": chartdb_schema,
        "tbls_schema": tbls_schema,
    }


def export_chartdb_artifacts(
    db_path: Path | None = None,
    work_dir: Path | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    """Export chartdb_schema.json, tbls_schema.json, and schema.dbml; return (chartdb_json, dbml, schema)."""
    out = export_schema_artifacts(db_path=db_path, work_dir=work_dir)
    return out["chartdb_json"], out["dbml"], out["chartdb_schema"]


def render_chartdb_erd_html(db_path: Path | None = None) -> str:
    """Render an interactive Medallion ERD & 4-tool export hub (DBML, ChartDB, tbls, Liam ERD)."""
    schema = introspect_sqlite_for_chartdb(db_path=db_path)
    tbls_schema = introspect_sqlite_for_tbls(db_path=db_path)
    _, col_docs = _collect_model_docs()
    dbml_text = generate_dbml(schema)
    chartdb_json_text = json.dumps(schema, indent=2)
    tbls_json_text = json.dumps(tbls_schema, indent=2)
    uid = f"cdb_{uuid.uuid4().hex[:8]}"

    pks_by_table: dict[str, set[str]] = {
        str(p["table"]): {c.strip() for c in str(p["column"]).split(",") if c.strip()}
        for p in schema.get("pk_info", [])
    }
    fks_by_table: dict[str, dict[str, str]] = {}
    for fk in schema.get("fk_info", []):
        fks_by_table.setdefault(str(fk["table"]), {})[str(fk["column"])] = (
            f"{fk['reference_table']}.{fk['reference_column']}"
        )
    cols_by_table: dict[str, list[dict[str, Any]]] = {}
    for col in schema.get("columns", []):
        cols_by_table.setdefault(str(col["table"]), []).append(col)

    layer_colors = {
        "Bronze": ("#92400e", "#fef3c7", "#d97706"),
        "Silver": ("#0369a1", "#e0f2fe", "#0284c7"),
        "Gold": ("#065f46", "#d1fae5", "#059669"),
        "Meta": ("#475569", "#f1f5f9", "#64748b"),
    }

    cards_html: list[str] = []
    for tbl in schema.get("tables", []):
        tname = str(tbl["table"])
        layer = _medallion_layer(tname)
        fg, bg, accent = layer_colors[layer]
        pk_set = pks_by_table.get(tname, set())
        fk_map = fks_by_table.get(tname, {})
        col_rows: list[str] = []
        for col in sorted(cols_by_table.get(tname, []), key=lambda c: int(c.get("ordinal_position", 0))):
            cname = str(col["name"])
            ctype = str(col["type"] or "text")
            cdoc = col_docs.get((tname, cname), "")
            badges = []
            if cname in pk_set:
                badges.append(
                    '<span style="background:#fef3c7;color:#92400e;padding:1px 5px;border-radius:4px;'
                    'font-size:10px;font-weight:700;">PK</span>'
                )
            if cname in fk_map:
                badges.append(
                    f'<span title="FK &rarr; {html.escape(fk_map[cname])}" style="background:#ede9fe;color:#5b21b6;'
                    'padding:1px 5px;border-radius:4px;font-size:10px;font-weight:700;">FK</span>'
                )
            title_attr = f' title="{html.escape(cdoc)}"' if cdoc else ""
            col_rows.append(
                f'<div{title_attr} style="display:flex;justify-content:space-between;align-items:center;gap:6px;'
                'padding:3px 0;border-bottom:1px solid #f1f5f9;font-size:11.5px;">'
                f'<span style="color:#0f172a;font-family:ui-monospace,monospace;">{html.escape(cname)} {" ".join(badges)}</span>'
                f'<span style="color:#64748b;font-size:10.5px;">{html.escape(ctype)}</span></div>'
            )
        t_comment = str(tbl.get("comment") or "")
        cards_html.append(
            f'<div style="flex:1 1 230px;max-width:320px;background:#ffffff;border:1px solid #e2e8f0;'
            f'border-top:3px solid {accent};border-radius:10px;padding:10px 12px;">'
            '<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:4px;">'
            f'<b style="font-size:12.5px;color:#0f172a;font-family:ui-monospace,monospace;">{html.escape(tname)}</b>'
            f'<span style="background:{bg};color:{fg};padding:1px 7px;border-radius:999px;font-size:10px;font-weight:700;">'
            f'{layer} &middot; {int(tbl["rows"]):,}</span></div>'
            + (
                f'<div style="font-size:10.5px;color:#64748b;margin-bottom:6px;line-height:1.35;">{html.escape(t_comment[:120])}</div>'
                if t_comment
                else ""
            )
            + f'<div style="max-height:175px;overflow-y:auto;">{"".join(col_rows)}</div></div>'
        )

    phys_pills = "".join(
        '<span style="display:inline-block;background:#f5f3ff;border:1px solid #ddd6fe;color:#5b21b6;'
        'padding:3px 8px;border-radius:6px;font-size:11px;font-family:ui-monospace,monospace;">'
        f"{html.escape(str(fk['table']))}.{html.escape(str(fk['column']))} &rarr; "
        f"{html.escape(str(fk['reference_table']))}.{html.escape(str(fk['reference_column']))}</span>"
        for fk in schema.get("fk_info", [])
    )
    virt_pills = "".join(
        '<span title="Logical lineage (virtual relation in tbls/Liam ERD &amp; DBML)" '
        'style="display:inline-block;background:#f0fdfa;border:1px dashed #5eead4;color:#0f766e;'
        'padding:3px 8px;border-radius:6px;font-size:11px;font-family:ui-monospace,monospace;">'
        f"{html.escape(str(r['table']))}.{html.escape(','.join(r['columns']))} &#x21E2; "
        f"{html.escape(str(r['parent_table']))}.{html.escape(','.join(r['parent_columns']))}</span>"
        for r in tbls_schema.get("relations", [])
        if r.get("virtual")
    )
    view_pills = "".join(
        f'<span title="{html.escape(_VIEW_DESCRIPTIONS.get(str(v["view_name"]), "Analytical SQL view"))}" '
        'style="display:inline-block;background:#eff6ff;border:1px solid #bfdbfe;color:#1d4ed8;'
        'padding:3px 8px;border-radius:6px;font-size:11px;font-family:ui-monospace,monospace;">'
        f"{html.escape(str(v['view_name']))}</span>"
        for v in schema.get("views", [])
    )

    def _copy_btn(elem_suffix: str, label: str, bg_hex: str) -> str:
        return (
            f'<button type="button" onclick="(function(){{const el=document.getElementById(\'{uid}_{elem_suffix}\');'
            f'if(navigator.clipboard){{navigator.clipboard.writeText(el.value);}}'
            f'this.textContent=\'Copied {label} ✓\';}}).call(this)" '
            f'style="background:{bg_hex};color:#ffffff;border:none;padding:6px 11px;border-radius:8px;'
            f'font-size:11.5px;font-weight:700;cursor:pointer;">Copy {label}</button>'
        )

    toolbar = (
        '<div style="display:flex;flex-wrap:wrap;align-items:center;gap:7px;margin-bottom:10px;">'
        + _copy_btn("cdb", "ChartDB SQLite JSON", "#0f766e")
        + _copy_btn("tbls", "tbls JSON (Liam ERD)", "#4f46e5")
        + _copy_btn("dbml", "DBML 2.0", "#0284c7")
        + f'<a href="{LIAM_ERD_URL}" target="_blank" rel="noopener noreferrer" '
        'style="background:#312e81;color:#eef2ff;text-decoration:none;padding:6px 11px;border-radius:8px;'
        'font-size:11.5px;font-weight:700;">Open Live Liam ERD &rarr;</a>'
        '<a href="https://app.chartdb.io" target="_blank" rel="noopener noreferrer" '
        'style="background:#0f172a;color:#f8fafc;text-decoration:none;padding:6px 11px;border-radius:8px;'
        'font-size:11.5px;font-weight:600;">Open ChartDB Editor &rarr;</a>'
        '<a href="https://dbdiagram.io/d" target="_blank" rel="noopener noreferrer" '
        'style="background:#f1f5f9;color:#334155;text-decoration:none;padding:6px 11px;border-radius:8px;'
        'font-size:11.5px;font-weight:600;border:1px solid #cbd5e1;">dbdiagram.io &rarr;</a>'
        "</div>"
        '<div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px;font-size:11px;color:#475569;">'
        '<code style="background:#f8fafc;padding:3px 7px;border-radius:6px;border:1px solid #e2e8f0;">'
        "tbls doc json://tbls_schema.json</code>"
        '<code style="background:#f8fafc;padding:3px 7px;border-radius:6px;border:1px solid #e2e8f0;">'
        "npx @liam-hq/cli erd build --format tbls --input tbls_schema.json</code>"
        '<code style="background:#f8fafc;padding:3px 7px;border-radius:6px;border:1px solid #e2e8f0;">'
        "docker run -p 8080:80 ghcr.io/chartdb/chartdb:latest</code></div>"
    )

    virt_count = sum(1 for r in tbls_schema.get("relations", []) if r.get("virtual"))
    export_details = (
        f'<textarea id="{uid}_cdb" style="display:none;">{html.escape(chartdb_json_text)}</textarea>'
        f'<textarea id="{uid}_tbls" style="display:none;">{html.escape(tbls_json_text)}</textarea>'
        f'<textarea id="{uid}_dbml" style="display:none;">{html.escape(dbml_text)}</textarea>'
        '<details style="margin-top:10px;border:1px solid #e2e8f0;border-radius:8px;padding:8px 12px;background:#f8fafc;">'
        '<summary style="cursor:pointer;font-size:12px;font-weight:700;color:#334155;">'
        f'Inspect DBML 2.0 Schema ({len(schema["tables"])} tables, {len(schema["fk_info"])} physical FKs, '
        f'{virt_count} logical lineage links, {len(schema["views"])} SQL views)</summary>'
        f'<pre style="margin:8px 0 0 0;padding:10px;background:#0f172a;color:#e2e8f0;border-radius:8px;'
        f'font-size:11px;overflow-x:auto;max-height:280px;">{html.escape(dbml_text)}</pre></details>'
    )

    rels_html = phys_pills + virt_pills
    return (
        toolbar
        + (f'<div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px;">{rels_html}</div>' if rels_html else "")
        + f'<div style="display:flex;flex-wrap:wrap;gap:10px;">{"".join(cards_html)}</div>'
        + (
            f'<div style="margin-top:10px;"><div style="font-size:11px;font-weight:700;text-transform:uppercase;'
            f'letter-spacing:0.05em;color:#475569;margin-bottom:5px;">Analytical SQL Views ({len(schema["views"])})</div>'
            f'<div style="display:flex;flex-wrap:wrap;gap:6px;">{view_pills}</div></div>'
            if view_pills
            else ""
        )
        + export_details
    )
