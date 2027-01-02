# Proposal

## Why

The thesis-form engine is built and verified but **dormant**: its evidence layer (surprise, significance,
coherence, QUALITY) is correct-but-empty until a trusted reader re-reads the corpus, and the current fetch
is one `model_info` call deep — it silently swallows failures, drops the license, and cannot grow the
corpus beyond the legacy ~51K. This change is the final phase: acquire the observed HuggingFace world
**once, comprehensively, across the fleet**, freeze it as an immutable record, and reconstruct the network
from that record — so the engine lights up on trusted data and the corpus can be re-interpreted forever
without touching HF again. Grounded in R45, the endorsed Astra consult, and the data contract in
`docs/internal/audit/04-hf-data-contract.md`.

## What Changes

- **A frozen raw-observation layer** between the HF client and `ModelContext`: a versioned, immutable
  `model-atlas.hf-observation` record (schema per audit-04 §C.5) capturing every datum HF offers —
  verbatim `model_info`, the `config.json` and `README.md` artifacts at a pinned `sha`, a reachability
  block, and window-labeled metrics — nothing interpreted. The defining acceptance criterion: a full
  network rebuild from the frozen record requires **zero network access**.
- **Widened discovery**: enumerate the full accessible HF inventory (not just re-read the existing table),
  then apply an explicit **membership policy** to decide which models get full acquisition + indexing. The
  corpus boundary is part of the measurement; every frozen release ships a membership manifest.
- **A unified HF client** under `sources/` with three consumers over one implementation: bulk acquisition,
  targeted acquisition, and **live inspection** (the thin wrapper, R44 — making `hf_get_model_detail`'s
  implicit fallback an explicit live-access option, full API filter surface).
- **Two composable DAGs**: an **acquisition DAG** (discover → membership → plan → dispatch via
  `squishos-fleet` → verify+index → validate coverage → seal) and an **interpretation DAG** (snapshot →
  extract → apply → derive → evaluate → publish), each independently runnable (acquire-without-rebuilding /
  rebuild-without-acquiring / reinterpret-a-subset).
- **Reachability as first-class (absence ≠ ignorance)**: every artifact carries one of `present | absent |
  unreachable | repo-missing`; a failed fetch never becomes an empty card that supersedes valid evidence.
  The pull refuses to start / seal when a mandatory datum is `unreachable`.
- **Hardened re-read runner**: bind the accepted-but-unused `source` and `shard_size`; a **durable
  completion ledger** (planned → acquired / confirmed-unavailable / excluded / unresolved) persisted across
  restarts; derive runs only on **verified corpus completion**, never on iterator exhaustion. **BREAKING**
  (internal): `reread.run_reread`/`nodes` signatures and the dedup/identity basis change.
- **Temporal dynamics implemented now**: window-labeled metric snapshots (rolling `downloads` vs cumulative
  `downloads_all_time`, both frozen and labeled), `velocity`, and the **chron** (daily metrics / periodic
  structural / periodic full reconciliation). Velocity activates once ≥2 snapshots accrue.
- **The G1–G5 fetch/engine fixes** from audit-04: license read from the `license:*` tag + card (not the
  absent `.license`); the certifier's quantization fields populated (or the inert rules retired); no silent
  swallow (G4); missing-count ≠ true-zero in the snapshot (G5); adapter-file fetch when `fingerprint` is
  wired (G3).
- **A fresh staging DB + acceptance gates + the eval rework**: build into a clean DB (the standing-blind
  `navigate` reads mean a rebuild-in-place would leave legacy rows in search); gates for acquisition /
  determinism / semantic integrity / navigation+Jeeves / operational recovery; rework the eval to measure
  thesis-correct behaviour on the now-trusted corpus. The old network stays serving until the new one
  passes and is published as a coherent generation.
- Absorbs the open fleet tasks of `trusted-reextraction-pipeline` (its `corpus-reread` dispatcher).

## Capabilities

### New Capabilities
- `corpus-acquisition`: how the observed HuggingFace world enters the system and is frozen — the unified HF
  client (bulk/targeted/live), discovery over the full inventory, the membership policy, the immutable
  `hf-observation` record with its reachability states, and the acquisition DAG. Owns the "don't start if a
  mandatory datum is unreachable" contract.
- `corpus-reread`: how a frozen record becomes a published network — the interpretation DAG, the hardened
  fleet runner, the durable completion ledger, the verified-completion gate before derive, the fresh-staging
  build, the acceptance gates, and the eval rework. (Extends the lineage introduced by
  `trusted-reextraction-pipeline`.)
- `temporal-dynamics`: how the corpus's change over time is measured — window-labeled metric snapshots,
  `velocity` and its individual/corpus-relative/stratified comparisons, and the chron refresh schedules.

### Modified Capabilities
<!-- None: no specs are published under openspec/specs/ yet; prior changes carry their deltas locally. -->

## Impact

- **New/changed code**: `sources/` (the unified client + the three consumers + the observation types);
  `reread/` (the acquisition + interpretation DAGs, the dispatcher, the ledger, recovery); a frozen-record
  writer outside `sources/` (preserving the import contract that the fetch layer never writes); `db.py`
  (metric-history window labels, reconciliation checkpoints); `dynamism.py` (velocity comparisons);
  `extraction/deterministic.py` + `certifier/` (G1/G2); `server.py` (explicit live-access tool);
  `evaluation/` (the eval rework + end-to-end acceptance cases).
- **New dependency**: the `squishos-fleet` clearinghouse interface (already on the machine) as the
  acquisition/extraction executor; Hamilton describes the DAGs, SquishOS does placement.
- **Operational**: one massive multi-node pull (hours/days), then a recurring chron; a pilot-cost
  measurement and an explicit launch review precede the full pull.
- **Data**: a new on-disk frozen-observation store (sharded, content-addressed, manifested) alongside the
  SQLite network; the network becomes a rebuildable artifact of it.
