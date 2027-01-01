"""Read-only query helpers for the semantic network database.

Separated from db.py (schema + CRUD) for cohesion — these functions
only read from the database, never write.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Sequence
from math import log

# SQLite caps bind parameters per statement (SQLITE_MAX_VARIABLE_NUMBER:
# 32766 since 3.32, 999 on older builds). The corpus is larger than either
# ceiling — 50,906 models as of the v0.4.0 asset — so an unfiltered candidate
# set splatted into one `IN (...)` raises OperationalError: too many SQL
# variables. Every IN over a candidate set MUST go through `chunked()`.
# Sized under the 999 floor so the same code is correct on an old SQLite.
SQL_VAR_CHUNK = 900


def get_model(conn: sqlite3.Connection, model_id: str) -> dict | None:
    """Get a model with all its positions, anchors, and metadata."""
    row = conn.execute(
        "SELECT * FROM models WHERE model_id = ?", (model_id,)
    ).fetchone()
    if not row:
        return None
    model = dict(row)

    model["positions"] = _fetch_positions(conn, model_id)
    model["anchors"] = _fetch_anchors(conn, model_id)
    model["links"] = _fetch_links(conn, model_id)
    model["metadata"] = _fetch_metadata(conn, model_id)

    return model


def _fetch_positions(conn: sqlite3.Connection, model_id: str) -> dict:
    rows = conn.execute(
        "SELECT bank, path_sign, path_depth, path_nodes, zero_state "
        "FROM model_positions WHERE model_id = ? AND status IS NOT 'superseded'",
        (model_id,),
    ).fetchall()
    return {
        p["bank"]: {
            "sign": p["path_sign"],
            "depth": p["path_depth"],
            "nodes": json.loads(p["path_nodes"]) if p["path_nodes"] else [],
            "zero_state": p["zero_state"],
        }
        for p in rows
    }


def _fetch_anchors(conn: sqlite3.Connection, model_id: str) -> list[dict]:
    rows = conn.execute(
        "SELECT a.label, a.bank, a.category, ma.weight, ma.confidence "
        "FROM model_anchors ma JOIN anchors a ON ma.anchor_id = a.anchor_id "
        "WHERE ma.model_id = ? AND ma.status IS NOT 'superseded'",
        (model_id,),
    ).fetchall()
    return [
        {
            "label": a["label"],
            "bank": a["bank"],
            "category": a["category"],
            "weight": a["weight"],
            "confidence": a["confidence"],
        }
        for a in rows
    ]


def _fetch_links(conn: sqlite3.Connection, model_id: str) -> dict:
    outgoing = conn.execute(
        "SELECT target_id, relation, weight FROM model_links WHERE source_id = ? AND status IS NOT 'superseded'",
        (model_id,),
    ).fetchall()
    incoming = conn.execute(
        "SELECT source_id, relation, weight FROM model_links WHERE target_id = ? AND status IS NOT 'superseded'",
        (model_id,),
    ).fetchall()
    return {
        "outgoing": [dict(link) for link in outgoing],
        "incoming": [dict(link) for link in incoming],
    }


def _fetch_metadata(conn: sqlite3.Connection, model_id: str) -> dict:
    rows = conn.execute(
        "SELECT key, value, value_type FROM model_metadata WHERE model_id = ?",
        (model_id,),
    ).fetchall()
    return {m["key"]: {"value": m["value"], "type": m["value_type"]} for m in rows}


def get_anchor_set(conn: sqlite3.Connection, model_id: str) -> set[str]:
    """Get the set of anchor labels for a model."""
    rows = conn.execute(
        "SELECT a.label FROM model_anchors ma "
        "JOIN anchors a ON ma.anchor_id = a.anchor_id "
        "WHERE ma.model_id = ? AND ma.status IS NOT 'superseded'",
        (model_id,),
    ).fetchall()
    return {r["label"] for r in rows}


def find_models_by_anchor(conn: sqlite3.Connection, anchor_label: str) -> list[str]:
    """Find all model_ids that have a given anchor."""
    rows = conn.execute(
        "SELECT ma.model_id FROM model_anchors ma "
        "JOIN anchors a ON ma.anchor_id = a.anchor_id "
        "WHERE a.label = ? AND ma.status IS NOT 'superseded'",
        (anchor_label,),
    ).fetchall()
    return [r["model_id"] for r in rows]


def find_models_by_bank_range(
    conn: sqlite3.Connection,
    bank: str,
    min_signed: int | None = None,
    max_signed: int | None = None,
) -> list[dict]:
    """Find models within a signed position range in a bank.

    Signed position = path_sign * path_depth.
    """
    query = (
        "SELECT model_id, path_sign, path_depth, (path_sign * path_depth) as signed_pos "
        "FROM model_positions WHERE bank = ? AND status IS NOT 'superseded'"
    )
    params: list = [bank]
    if min_signed is not None:
        query += " AND (path_sign * path_depth) >= ?"
        params.append(min_signed)
    if max_signed is not None:
        query += " AND (path_sign * path_depth) <= ?"
        params.append(max_signed)
    query += " ORDER BY signed_pos"
    return [dict(r) for r in conn.execute(query, params).fetchall()]


def compute_anchor_idf(conn: sqlite3.Connection) -> dict[str, float]:
    """Compute IDF for all anchors: log(N / count_models_with_anchor_as_evidence).

    Returns {anchor_label: idf_value}. Rare anchors get high IDF, ubiquitous anchors get low IDF.

    The document frequency counts only TRUSTED holdings — a row that is stamped (`reader_version`
    non-NULL) AND `status = 'known'`, i.e. `is_trusted`. IDF feeds surprise, and surprise reads
    warranted anchors only (thesis §5: "an inferred label cannot make a model look rare that is
    not"), so an interpolated holding must not change a trusted anchor's rarity. This keeps the
    evidence layer's rarity on the knowable side of the fence; it is dormant on a legacy corpus
    (NULL `reader_version` is not trusted) until a trusted reader re-reads the models.
    """
    total = conn.execute("SELECT COUNT(*) FROM models").fetchone()[0]
    if total == 0:
        return {}
    rows = conn.execute(
        "SELECT a.label, COUNT(ma.model_id) as cnt "
        "FROM anchors a LEFT JOIN model_anchors ma ON a.anchor_id = ma.anchor_id "
        "AND ma.reader_version IS NOT NULL AND ma.status = 'known' "
        "GROUP BY a.anchor_id, a.label"
    ).fetchall()
    return {r["label"]: log(total / max(r["cnt"], 1)) for r in rows}


def _in_clause(n: int) -> str:
    """Build a parameterized IN clause with *n* placeholders."""
    return ",".join("?" for _ in range(n))


def chunked(items: list[str], size: int = SQL_VAR_CHUNK) -> Iterator[list[str]]:
    """Yield `items` in slices that fit under SQLite's bind-parameter cap.

    Chunks are disjoint and cover `items` exactly once, so a caller that
    SUMs per-group counts across chunks gets the same total a single query
    would have produced.
    """
    for start in range(0, len(items), size):
        yield items[start : start + size]


def batch_get_positions(
    conn: sqlite3.Connection, model_ids: list[str]
) -> dict[str, dict[str, tuple[int, int]]]:
    """Batch-fetch bank positions for a set of models.

    Returns {model_id: {bank: (sign, depth)}}.
    """
    if not model_ids:
        return {}
    result: dict[str, dict[str, tuple[int, int]]] = {}
    for chunk in chunked(model_ids):
        sql = (
            "SELECT model_id, bank, path_sign, path_depth "
            "FROM model_positions WHERE status IS NOT 'superseded' AND model_id IN (%s)" % _in_clause(len(chunk))
        )
        for r in conn.execute(sql, chunk).fetchall():
            result.setdefault(r["model_id"], {})[r["bank"]] = (
                r["path_sign"],
                r["path_depth"],
            )
    return result


def batch_get_position_signals(
    conn: sqlite3.Connection, model_ids: list[str]
) -> dict[str, dict[str, tuple[int, int, float, str, str | None]]]:
    """Returns {model_id: {bank: (sign, depth, confidence, status, reader_version)}}."""
    if not model_ids:
        return {}
    result: dict[str, dict[str, tuple[int, int, float, str, str | None]]] = {}
    for chunk in chunked(model_ids):
        sql = (
            "SELECT model_id, bank, path_sign, path_depth, confidence, status, reader_version "
            "FROM model_positions WHERE status IS NOT 'superseded' AND model_id IN (%s)" % _in_clause(len(chunk))
        )
        for r in conn.execute(sql, chunk).fetchall():
            result.setdefault(r["model_id"], {})[r["bank"]] = (
                r["path_sign"], r["path_depth"], r["confidence"], r["status"], r["reader_version"],
            )
    return result


def batch_get_position_cells(
    conn: sqlite3.Connection, model_ids: list[str]
) -> dict[str, dict[str, tuple[int, str, str]]]:
    """Returns {model_id: {bank: (mask_int, layer, warrant)}}. The 'known' layer wins over
    'interpolated' for one bank. `mask` is parsed from its hex storage into an int."""
    if not model_ids:
        return {}
    result: dict[str, dict[str, tuple[int, str, str]]] = {}
    for chunk in chunked(model_ids):
        sql = (
            "SELECT model_id, bank, layer, mask, warrant FROM model_position_cells "
            "WHERE mask IS NOT NULL AND model_id IN (%s)" % _in_clause(len(chunk))
        )
        for r in conn.execute(sql, chunk).fetchall():
            banks = result.setdefault(r["model_id"], {})
            if r["bank"] in banks and banks[r["bank"]][1] == "known":
                continue
            if r["bank"] not in banks or r["layer"] == "known":
                banks[r["bank"]] = (int(r["mask"], 16), r["layer"], r["warrant"] or "")
    return result


def batch_get_anchor_sets(
    conn: sqlite3.Connection, model_ids: list[str]
) -> dict[str, set[str]]:
    """Batch-fetch anchor label sets for a set of models.

    Returns {model_id: {anchor_label, ...}}.
    """
    if not model_ids:
        return {}
    rows: list[sqlite3.Row] = []
    for chunk in chunked(model_ids):
        sql = (
            "SELECT ma.model_id, a.label "
            "FROM model_anchors ma JOIN anchors a ON ma.anchor_id = a.anchor_id "
            "WHERE ma.status IS NOT 'superseded' AND ma.model_id IN (%s)" % _in_clause(len(chunk))
        )
        rows.extend(conn.execute(sql, chunk).fetchall())
    result: dict[str, set[str]] = {}
    for r in rows:
        result.setdefault(r["model_id"], set()).add(r["label"])
    return result


def batch_get_warranted_anchor_sets(
    conn: sqlite3.Connection, model_ids: list[str]
) -> dict[str, set[str]]:
    """Like `batch_get_anchor_sets`, but only anchors whose row `is_trusted` (T-A3, T-Enc2, R43):
    a legacy (reader_version NULL) anchor is not admitted evidence, and neither is a superseded or
    an interpolated one. Returns {model_id: {label, ...}}."""
    if not model_ids:
        return {}
    result: dict[str, set[str]] = {}
    for chunk in chunked(model_ids):
        sql = (
            "SELECT ma.model_id, a.label, ma.reader_version, ma.status "
            "FROM model_anchors ma JOIN anchors a ON ma.anchor_id = a.anchor_id "
            "WHERE ma.model_id IN (%s)" % _in_clause(len(chunk))
        )
        for r in conn.execute(sql, chunk).fetchall():
            if is_trusted(r["reader_version"], r["status"]):
                result.setdefault(r["model_id"], set()).add(r["label"])
    return result


def batch_get_metadata_float(
    conn: sqlite3.Connection, key: str, model_ids: Sequence[str]
) -> dict[str, float]:
    """{model_id: float(value)} for the overflow metadata row `key` of each model in `model_ids`.
    A model with no row for `key` is absent from the result; the caller supplies the default."""
    ids = list(model_ids)
    if not ids:
        return {}
    out: dict[str, float] = {}
    for chunk in chunked(ids):
        sql = (
            "SELECT model_id, value FROM model_metadata "
            "WHERE key = ? AND model_id IN (%s)" % _in_clause(len(chunk))
        )
        for r in conn.execute(sql, [key, *chunk]).fetchall():
            out[r["model_id"]] = float(r["value"])
    return out


def fetch_coherence_relations(
    conn: sqlite3.Connection, model_ids: list[str]
) -> dict[str, dict[str, str]]:
    """{model_id: {bank: relation}} from model_coherence. Empty until the re-read populates it.

    A database that has not been migrated yet has no model_coherence table; it reads as empty
    (neutral coherence), not as an error. Any other operational error still propagates."""
    if not model_ids:
        return {}
    result: dict[str, dict[str, str]] = {}
    try:
        for chunk in chunked(model_ids):
            sql = (
                "SELECT model_id, bank, relation FROM model_coherence WHERE model_id IN (%s)"
                % _in_clause(len(chunk))
            )
            for r in conn.execute(sql, chunk).fetchall():
                result.setdefault(r["model_id"], {})[r["bank"]] = r["relation"]
    except sqlite3.OperationalError as exc:
        if "no such table: model_coherence" not in str(exc):
            raise
        return {}
    return result


def network_stats(conn: sqlite3.Connection) -> dict:
    """Get summary statistics about the network."""
    model_count = conn.execute("SELECT COUNT(*) FROM models").fetchone()[0]
    anchor_count = conn.execute("SELECT COUNT(*) FROM anchors").fetchone()[0]
    link_count = conn.execute("SELECT COUNT(*) FROM model_links WHERE status IS NOT 'superseded'").fetchone()[0]
    position_count = conn.execute("SELECT COUNT(*) FROM model_positions WHERE status IS NOT 'superseded'").fetchone()[0]

    bank_counts = {
        row["bank"]: row["cnt"]
        for row in conn.execute(
            "SELECT bank, COUNT(*) as cnt FROM model_positions WHERE status IS NOT 'superseded' GROUP BY bank"
        ).fetchall()
    }
    source_counts = {
        row["source"]: row["cnt"]
        for row in conn.execute(
            "SELECT source, COUNT(*) as cnt FROM models GROUP BY source"
        ).fetchall()
    }

    return {
        "total_models": model_count,
        "total_anchors": anchor_count,
        "total_links": link_count,
        "total_positions": position_count,
        "models_per_bank": bank_counts,
        "models_per_source": source_counts,
    }


def is_trusted(reader_version: str | None, status: str | None = "known") -> bool:
    """Whether a position/link/anchor row is trusted as evidence on the new path (R36, R43).

    The composite gate: a row is trusted iff it was stamped by a reader (non-NULL `reader_version`)
    AND its status is the knowable one, KNOWN (`'known'`, `standing.Status.KNOWN`). Only observed
    or stated facts are evidence. An INTERPOLATED row (`'interpolated'`) is inferred, so it is NOT
    trusted even when a reader stamped it (the knowable/inferable fence, R5, R43). A PROPOSED row
    (`'proposed'`) is not knowable either, and a superseded row (`'superseded'`) is retracted
    (T-Enc2). A status of None is not KNOWN, so it is not trusted. A legacy row (NULL
    `reader_version`) is NOT trusted — its standing came from the old guesswork and must be
    re-read before it counts as evidence (T-A3). A row retracted by a re-read card is NOT trusted
    either: its fact must not count as independent corroboration (T-Enc2). `status` defaults to
    KNOWN, so a caller that passes only `reader_version` gets the knowable answer. This is a read
    gate only: the writers are unchanged, so a card-stated inferred row keeps its reader stamp and
    T-Enc2 retraction can still find it. The standing-blind search is unaffected until migrated.
    """
    return reader_version is not None and status == "known"
