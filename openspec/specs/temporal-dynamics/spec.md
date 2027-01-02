# temporal-dynamics Specification

## Purpose
How ModelAtlas measures the corpus's change over time: window-labeled metric snapshots, velocity and its
individual / corpus-relative / stratified readings, and the chron refresh schedules that accumulate the
history QUALITY's dynamism sign consumes. The measurement is implemented now; the history it needs accrues
over time.

## Requirements

### Requirement: Window-labeled metric snapshots
Every metric snapshot MUST record the window semantics of each metric, so a velocity is only ever computed
across like windows.

#### Scenario: Each metric carries its window and timestamp
- **WHEN** a metric snapshot is recorded for a model
- **THEN** each metric is stored with its `captured_at` and its window label — `downloads` as a rolling 30-day count, `downloads_all_time` as cumulative, `likes` as cumulative — and both the rolling and the cumulative download series are frozen

#### Scenario: Rolling and cumulative are not conflated
- **WHEN** velocity is computed
- **THEN** a rolling-window count's change is read as a windowed rate and a cumulative count's change as a non-negative first difference; the two are never treated as the same quantity

### Requirement: Velocity activates on sufficient history
Velocity MUST be computed once a model has at least two snapshots over time; below that it MUST be explicitly
unresolved, never fabricated.

#### Scenario: Cold start is unresolved
- **WHEN** a model has fewer than two metric snapshots
- **THEN** its velocity is unresolved (the POS|NEG residual for the QUALITY dynamism sign), not a defaulted or faked value

#### Scenario: A second snapshot yields a velocity
- **WHEN** a model has two or more snapshots across distinct capture times
- **THEN** a velocity (change per unit time) is computed from them

### Requirement: Velocity comparisons
Velocity MUST support the comparisons that make a change meaningful.

#### Scenario: Three readings of a change
- **WHEN** a model's velocity is available
- **THEN** it can be read as individual dynamics (against the model's own prior behaviour), corpus-relative dynamics (against the contemporaneous distribution of changes), and stratified dynamics (against comparable models by kind, size, architecture, domain, or age)

### Requirement: The chron refresh schedules
A recurring refresh MUST keep the frozen record and the network current, on cadences matched to how fast each
kind of datum changes; one production pipeline MUST serve all of them.

#### Scenario: Metric-only refresh
- **WHEN** the frequent (e.g. daily) refresh runs
- **THEN** it collects the inexpensive changing popularity values for every member with a consistent timestamp and window label, without re-fetching unchanged artifacts

#### Scenario: Structural refresh
- **WHEN** the periodic structural refresh runs
- **THEN** it discovers new models and changed revisions, fetches changed artifacts while reusing still-valid captured content, and records removals, access changes, and identity changes explicitly

#### Scenario: Full reconciliation
- **WHEN** the periodic full inventory reconciliation runs
- **THEN** it re-checks corpus membership and repairs gaps that incremental refresh could have missed
