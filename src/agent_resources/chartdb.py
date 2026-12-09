"""ChartDB (https://github.com/chartdb/chartdb) SQLite schema introspection, JSON/DBML export, and ERD renderer."""
from __future__ import annotations

import html
import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any

from .clients import DB_PATH, WORK_DIR

_INTERNAL_TABLES = frozenset({"alembic_version"})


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


def introspect_sqlite_for_chartdb(db_path: Path | None = None, *, include_internal: bool = False) -> dict[str, Any]:
    """Introspect a SQLite database into the exact ChartDB SQLite JSON import schema."""
    path = db_path or DB_PATH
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
            tables.append({"schema": "", "table": tname, "rows": row_count, "type": "BASE TABLE", "comment": ""})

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

            for _fid, _seq, ref_table, from_col, to_col, on_upd, on_del, _match in conn.execute(
                f'PRAGMA foreign_key_list("{tname}")'
            ).fetchall():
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

            for _iseq, idx_name, is_unique, _origin, _partial in conn.execute(
                f'PRAGMA index_list("{tname}")'
            ).fetchall():
                idx_cols = conn.execute(f'PRAGMA index_info("{idx_name}")').fetchall()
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


def generate_dbml(schema: dict[str, Any]) -> str:
    """Convert a ChartDB schema dict into clean DBML (Database Markup Language) for ChartDB / dbdiagram."""
    pks_by_table: dict[str, set[str]] = {
        str(p["table"]): {c.strip() for c in str(p["column"]).split(",") if c.strip()}
        for p in schema.get("pk_info", [])
    }
    cols_by_table: dict[str, list[dict[str, Any]]] = {}
    for col in schema.get("columns", []):
        cols_by_table.setdefault(str(col["table"]), []).append(col)

    lines: list[str] = [
        f"// ChartDB / DBML Schema for {schema.get('database_name', 'agent_resources_medallion')} (SQLite {schema.get('version', '')})",
        "// Import into ChartDB: https://github.com/chartdb/chartdb",
        "",
    ]
    for tbl in schema.get("tables", []):
        tname = str(tbl["table"])
        pk_set = pks_by_table.get(tname, set())
        lines.append(f"Table {tname} {{")
        for col in sorted(cols_by_table.get(tname, []), key=lambda c: int(c.get("ordinal_position", 0))):
            cname = str(col["name"])
            ctype = str(col["type"] or "text")
            attrs: list[str] = []
            if cname in pk_set:
                attrs.append("pk")
            if str(col.get("nullable", "true")).lower() == "false":
                attrs.append("not null")
            attr_str = f" [{', '.join(attrs)}]" if attrs else ""
            lines.append(f"  {cname} {ctype}{attr_str}")
        lines.append("}")
        lines.append("")

    for fk in schema.get("fk_info", []):
        lines.append(
            f"Ref: {fk['table']}.{fk['column']} > {fk['reference_table']}.{fk['reference_column']}"
        )
    return "\n".join(lines).rstrip() + "\n"


def export_chartdb_artifacts(
    db_path: Path | None = None,
    work_dir: Path | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    """Export chartdb_schema.json and schema.dbml into work_dir and return their paths + payload."""
    dst_dir = work_dir or WORK_DIR
    dst_dir.mkdir(parents=True, exist_ok=True)
    schema = introspect_sqlite_for_chartdb(db_path=db_path)
    json_path = dst_dir / "chartdb_schema.json"
    dbml_path = dst_dir / "schema.dbml"
    json_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")
    dbml_path.write_text(generate_dbml(schema), encoding="utf-8")
    return json_path, dbml_path, schema


def render_chartdb_erd_html(db_path: Path | None = None) -> str:
    """Render an interactive Medallion ERD & ChartDB export panel for notebooks."""
    schema = introspect_sqlite_for_chartdb(db_path=db_path)
    dbml_text = generate_dbml(schema)
    json_text = json.dumps(schema, indent=2)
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
            col_rows.append(
                '<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;'
                'padding:3px 0;border-bottom:1px solid #f1f5f9;font-size:11.5px;">'
                f'<span style="color:#0f172a;font-family:ui-monospace,monospace;">{html.escape(cname)} {" ".join(badges)}</span>'
                f'<span style="color:#64748b;font-size:10.5px;">{html.escape(ctype)}</span></div>'
            )
        cards_html.append(
            f'<div style="flex:1 1 230px;max-width:320px;background:#ffffff;border:1px solid #e2e8f0;'
            f'border-top:3px solid {accent};border-radius:10px;padding:10px 12px;">'
            '<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:6px;">'
            f'<b style="font-size:12.5px;color:#0f172a;font-family:ui-monospace,monospace;">{html.escape(tname)}</b>'
            f'<span style="background:{bg};color:{fg};padding:1px 7px;border-radius:999px;font-size:10px;font-weight:700;">'
            f'{layer} &middot; {int(tbl["rows"]):,}</span></div>'
            f'<div style="max-height:175px;overflow-y:auto;">{"".join(col_rows)}</div></div>'
        )

    rel_pills = "".join(
        '<span style="display:inline-block;background:#f5f3ff;border:1px solid #ddd6fe;color:#5b21b6;'
        'padding:3px 8px;border-radius:6px;font-size:11px;font-family:ui-monospace,monospace;">'
        f"{html.escape(str(fk['table']))}.{html.escape(str(fk['column']))} &rarr; "
        f"{html.escape(str(fk['reference_table']))}.{html.escape(str(fk['reference_column']))}</span>"
        for fk in schema.get("fk_info", [])
    )
    view_pills = "".join(
        '<span style="display:inline-block;background:#f0fdfa;border:1px solid #99f6e4;color:#0f766e;'
        'padding:3px 8px;border-radius:6px;font-size:11px;font-family:ui-monospace,monospace;">'
        f"{html.escape(str(v['view_name']))}</span>"
        for v in schema.get("views", [])
    )

    toolbar = (
        '<div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-bottom:12px;">'
        f'<button type="button" onclick="(function(){{const el=document.getElementById(\'{uid}_json\');'
        'if(navigator.clipboard){navigator.clipboard.writeText(el.value);}'
        'this.textContent=\'Copied ChartDB JSON ✓\';}}).call(this)" '
        'style="background:#0f766e;color:#ffffff;border:none;padding:6px 12px;border-radius:8px;'
        'font-size:12px;font-weight:700;cursor:pointer;">Copy ChartDB SQLite JSON</button>'
        '<a href="https://app.chartdb.io" target="_blank" '
        'style="background:#0f172a;color:#f8fafc;text-decoration:none;padding:6px 12px;border-radius:8px;'
        'font-size:12px;font-weight:600;">Open ChartDB Editor &rarr;</a>'
        '<a href="https://github.com/chartdb/chartdb" target="_blank" '
        'style="background:#f1f5f9;color:#334155;text-decoration:none;padding:6px 12px;border-radius:8px;'
        'font-size:12px;font-weight:600;border:1px solid #cbd5e1;">OSS ChartDB (GitHub)</a>'
        '<code style="font-size:11px;background:#f8fafc;padding:4px 8px;border-radius:6px;border:1px solid #e2e8f0;color:#475569;">'
        "docker run -p 8080:80 ghcr.io/chartdb/chartdb:latest</code></div>"
    )
    export_details = (
        f'<textarea id="{uid}_json" style="display:none;">{html.escape(json_text)}</textarea>'
        '<details style="margin-top:10px;border:1px solid #e2e8f0;border-radius:8px;padding:8px 12px;background:#f8fafc;">'
        '<summary style="cursor:pointer;font-size:12px;font-weight:700;color:#334155;">'
        f'Inspect DBML &amp; ChartDB JSON ({len(schema["tables"])} tables, {len(schema["fk_info"])} FKs, {len(schema["views"])} SQL views)</summary>'
        f'<pre style="margin:8px 0 0 0;padding:10px;background:#0f172a;color:#e2e8f0;border-radius:8px;'
        f'font-size:11px;overflow-x:auto;max-height:260px;">{html.escape(dbml_text)}</pre></details>'
    )

    return (
        toolbar
        + (f'<div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px;">{rel_pills}</div>' if rel_pills else "")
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
