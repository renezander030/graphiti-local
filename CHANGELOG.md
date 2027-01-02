# Changelog

## Unreleased

- The MCP server answers both the 2025 initialization handshake and the 2026-07-28 protocol, over stdio and HTTP. It now needs the MCP Python SDK 2.4.1 or newer.
- An input or output path that begins with an unknown home-directory name, such as `~draft.jsonl`, returns the normal JSON error instead of a traceback.
- A retirement that stops partway keeps its claim once a fact has ended or a write is uncertain, so it can be retried but no longer rejected. Progress is saved around each write, and the archive lists facts ended by earlier attempts as retired instead of already invalid.
- A queued retirement with an empty `valid_at` uses the drain time instead of failing on every drain.
- A decision that is not text is refused with the file and line named.
- `kg-ingest --review-output` and decision templates need a new output filename. An existing snapshot or decision file is kept, so staging again cannot reset a review. This replaces the reuse of hidden review outputs described under 0.14.0.
- A queue file that is not UTF-8 is refused with the file and line named.
- Graph exports, staging and restore promotion also protect every link in a chain of symbolic links to an embedded graph, the writer lock files and the embedder records.
- MCP `get_episode_entities` keeps nodes and edges that share a UUID in different groups.

## 0.14.0

- `kg verify` compares a fact's group and UUID, so an ended copy in one group does not invalidate a current copy in another.
- Duplicate reports ignore emoji presentation selectors and unattached marks. Keycap decoration is ignored while its digit remains; consecutive vowel marks after a letter remain meaningful.
- `kg-ingest --review-output` refuses aliases of source documents, configuration and embedded graph files before extraction; its generated decision file is checked too. Home-directory paths are expanded before comparison. Directory checks use the same discovery as import, so hidden review outputs can be reused. Graph exports and restore promotion snapshots also preserve configuration, secret files and embedded graph inputs from every configured group, including the pinned engine's WAL, checkpoint, shadow, temporary, marker and checkpoint-lock files.
- An approved proposal, including a retirement, with an invalid date or a removed group fails individually during drain; its claim is released and other approved proposals can still land. A retirement interrupted by an invalid value reports confirmed and uncertain writes instead of reporting success.
- FalkorDB searches prefer a current fact over an ended copy with the same UUID in another group, regardless of group order.
- Invalid import dates in JSON objects, lists and folders name the source file and record number.
- `kg episodes --limit 0` exits 2 with "episode limit must be a positive integer"; 0.13.0 returned an empty list.
- Import `valid_at` values of empty text, 0, false, [] or {} used to mean import time and are now refused; leave the field out or use null.
- A queue row that is not an object also stops `kg ask`, `kg pending` and `kg propose`, with the file and line named.

- Fact duplicate clusters compare copies within one group, so independent graphs sharing endpoint UUIDs remain separate.

- Duplicate reports retain Unicode letters, digits and vowel marks, and treat composed and decomposed spellings alike.

- Imports validate `valid_at` as an ISO date, timestamp or null before planning or opening a graph.

- Snapshot reads require non-empty text UUIDs and text group names before review or restore; legacy missing groups remain supported.

- Queue reads refuse non-object JSON rows before an approval or rejection can rewrite the file and lose them.

- Review templates and approved snapshots refuse output paths that overwrite either input, including symbolic links and hard links.

- Group-spanning graph reports keep records that share a UUID in different groups.

- Names with two Latin letters (a-z) or digits keep distinct similarity-index entries. This does not change which entities are merged: the pinned core skips fuzzy matching for every two-character name.

- `kg episodes --limit` and MCP `get_episodes` return the requested number of most recent episodes across all selected groups.

### FalkorDB search ranking

A search over several FalkorDB groups now gives the best match first regardless of the order in which the groups are named. Candidates from all groups are ranked together instead of comparing positions calculated separately inside each group.

On synthetic data, the backend check returned the best match first in 52 of 52 searches on FalkorDB 6.4.1, compared with 26 of 52 in the recorded 0.12.0 baseline. Neo4j 5.26.35 stayed at 52 of 52. The test endpoints used local model stubs; these numbers do not establish behavior with real models or real embeddings.

A vector search over several groups makes one additional embedding request. When an extra lookup or embedding request fails or takes too long, the search logs a warning and returns its results; the best match may then appear below first place. A query with many words over a very large group can still hit FalkorDB's original query timeout.

Not tested: real models, real embeddings, the MCP server's own search tools, other rerankers, other FalkorDB versions, vector searches in very large groups, and simultaneous searches over a large group. The eight-query limit applies separately to each search, so parallel requests can together exceed the database queue; behavior under that saturation remains unmeasured.

This correction follows 0.13.0. The new-record import repair already included in 0.13.0 is not part of this change.

## 0.13.0

New installs work again, a graph survives a killed writer, and nine fixes cover model
defaults, imports, snapshots, reviews and restores.

### Before you upgrade

- **Python 3.11 or newer is required**, because Ladybug 0.24 requires it.
- **The upgrade of an embedded graph is one-way, so export first.** Your graph keeps its
  data, but the first time this version opens it for writing it changes the file, and the
  old version cannot open it afterwards. Before upgrading, save a snapshot with
  `kg export --output ./before-upgrade.jsonl`; after upgrading, run
  `kg-ladybug-setup --database PATH --apply` once for each graph file. It installs the new
  extensions and rebuilds the search indexes. Until then, searches stop with an error that
  names this command
  ([upgrade steps](https://github.com/renezander030/graphiti-local/blob/main/docs/reference.md#upgrading-an-embedded-graph)).
- **Tested on Linux amd64 only**, not on Mac, Windows or arm Linux.

### Installation and the embedded graph

- A new install works again. The search extensions for Ladybug 0.19 are no longer all
  offered for download, so setup and the container build stopped. This release uses
  Ladybug 0.24 (`>=0.24.1,<0.25`).
- A graph whose writer was killed while saving embeddings opens again with every saved
  record, and it can be read while a writer is running. Search is repaired by
  `kg-ladybug-setup` or by the next writer; until then every request reports the problem
  instead of returning incomplete answers, and a running server continues without a restart
  ([details](https://github.com/renezander030/graphiti-local/blob/main/docs/reference.md#after-a-writer-was-killed)).
- When a graph's write-ahead log is damaged, the error says so and gives steps that can be
  undone. While a program may still be writing to the graph, it asks you to wait instead.
- A graph opened through a symbolic link shows every saved record after a writer was killed.
- `kg-ladybug-setup` names the extension it could not install, the Ladybug version and
  what to do, instead of ending in a traceback.
- Commands that are printed for copying work for paths with spaces and quotes.
- `kg doctor` waits up to 120 seconds for the first embedding, because a freshly pulled
  model has to load first; before, a slow first load failed the documented setup.

### Models

- Extraction and the opt-in OpenAI reranker now default to GPT-6 Luna, with request
  parameters it accepts and numeric relevance scores. A model set in your configuration
  stays as it is ([reference](https://github.com/getzep/graphiti/pull/2275)).

### Imports

- The first import into a new graph works: an episode with a stable identity is created
  before extraction when the pinned core expects it to exist. Retries and group routing
  are unchanged.
- JSON and JSONL records whose name or body is null or structured are refused
  ([reference](https://github.com/renezander030/graphiti-local/blob/main/src/kg_mcp/ingest.py)).
- Two different records can no longer share one resume key when their fields contain the
  separator character. Existing normal keys stay valid
  ([reference](https://github.com/renezander030/graphiti-local/blob/main/src/kg_mcp/ingest.py)).
- `kg doctor` tests write access with a temporary file of its own, so it no longer removes
  a file of yours that has the same name
  ([reference](https://github.com/renezander030/graphiti-local/blob/main/src/kg_mcp/doctor.py)).

### Snapshots, reviews and restores

- Snapshot exports keep records of different kinds or groups that share a UUID
  ([group isolation](https://github.com/renezander030/graphiti-local/pull/5)).
- A review decision that names only a UUID is refused when several groups have a fact with
  that UUID; export those groups separately
  ([group isolation](https://github.com/renezander030/graphiti-local/pull/5)).
- Reviews of snapshots from older versions are tied to the actual content of each fact
  ([reference](https://github.com/renezander030/graphiti-local/blob/main/src/kg_mcp/review.py)).
- Snapshots with duplicate records, or records that collide in the target group, are
  refused before anything is written ([reference](https://github.com/mem0ai/mem0/issues/7879)).
- A restore to Neo4j connects facts only to entities of the selected group
  ([reference](https://github.com/getzep/graphiti/issues/2254)).

## 0.12.0

- Stop application-level retries after terminal model-provider HTTP 400, 401, 403,
  404 or 422 errors on the Responses-mode extraction client. Preserve the original
  error, JSON-repair retries and transient-error handling
  ([getzep/graphiti#2180](https://github.com/getzep/graphiti/issues/2180)).
- Give the LLM client its own copy of each call's messages, so schema, language and
  retry text no longer accumulate in the caller's list and a repeated call sends the
  same request (https://github.com/getzep/graphiti/issues/2059).
- Read secrets from files with `${file:/path}` in any config value (Docker/systemd secrets); a missing or unreadable file is refused without printing its content. https://github.com/getzep/graphiti/issues/1887
- Record provider-reported token usage from the OpenAI-compatible chat client in its token tracker, so usage totals are no longer zero (https://github.com/getzep/graphiti/issues/2058).
- Rank fact and entity searches over several FalkorDB groups by score across all groups and keep the candidate limit, instead of following group order (https://github.com/getzep/graphiti/issues/2014).
- Neo4j fulltext searches over several groups now match every group, not only the last: the Lucene group filter is parenthesized before `AND` (https://github.com/getzep/graphiti/issues/2080).
- Store nested attribute values (maps, lists of maps) as JSON text on Neo4j and FalkorDB instead of aborting the episode; Ladybug is unchanged (https://github.com/getzep/graphiti/issues/1885).
- Create FalkorDB full-text indexes with one `CREATE FULLTEXT INDEX` statement per field, which FalkorDB 6.x accepts; the procedure form graphiti-core uses fails there (https://github.com/getzep/graphiti/issues/1947).
- `kg retire --proposal` lists the facts the retracted proposal had ended (`ended_by_retracted`); they are surfaced for their own review, not restored, because the graph does not record what else ends them (https://github.com/getzep/graphiti/issues/2165).

## 0.11.1

- Recheck embedder identity after acquiring the Ladybug writer lock, before opening
  the graph. A waiting ingest or restore now refuses a changed or damaged identity
  left by the preceding writer instead of using a stale validation result.

## 0.11.0

- Refuse writes when an existing embedder record is malformed or lacks a valid model
  and dimension identity, or when workspace and sidecar identities disagree.
  `kg doctor` reports a failure; damaged metadata is preserved
  for recovery. A missing record still allows a new graph.
- Retry HTTP 429 and 5xx responses using the provider status code, including
  OpenAI-compatible SDK errors. Retries retain the configured attempt limit and
  stable episode identity; other explicit 4xx responses are not retried.

## 0.10.0

This release makes the reviewed write path safe to run from more than one place,
lets a reviewer take back a fact that was approved by mistake, and tightens what reads
and the secret gate let through.

### Added

- `kg retire GROUP --proposal ID --reason "..."` retracts a drained proposal: it files
  a retirement of the current facts that proposal's episodes alone produced, and lists
  the facts another episode restates as `kept`. The item records `retracts: ID`.
- `kg-workspace approve ID --drain` approves and lands in one step.
- `kg-workspace list --approved` lists approved items waiting for a drain, with who
  approved each one.

### Changed

- One drain runs at a time per workspace. A second `drain --apply` returns at once with
  `busy: "another drain is running"` and exits 0, so a cron drain and a manual one can
  no longer write the same item twice.
- An item that fails to land with no fact landed goes back to the reviewer and can be
  rejected; claims a stopped drain left behind are released by the next drain. Items
  with a landed fact keep their claim.
- `kg edge` shows only facts of the configured groups, as the MCP tool already did. A
  backend failure is reported as an error instead of "edge not found", and a failed
  episode lookup fails the command instead of showing the fact without its sources.
- Ingestion retries rate-limit and quota answers (HTTP 429, `RESOURCE_EXHAUSTED`,
  overloaded) with backoff, and no longer retries an answer the model cut off at
  `llm.max_tokens`: that fails at once, naming the setting to raise.
- The secret gate refuses current GitLab, npm, PyPI, Stripe, Google OAuth, Slack app,
  AWS temporary, DigitalOcean, SendGrid and Shopify token formats.

### Tidy-up

- Four behavior-preserving refactors of the drain, the Ladybug engine version, the
  ingest retry step and restore's group rule; no change to commands, options, output or
  stored formats.

## 0.9.0

This release lets a configured rule approve the facts whose evidence speaks for itself,
while every inference and every correction still waits for a person.

### Added

- `workspace.auto_approve` (empty by default) lists rules that approve a new fact at
  filing: `{fact_type: source-fact, require: source-link}` approves a fact that names
  its `--source` and `--link`; `{fact_type: action-record, require: said}` approves one
  that carries the reviewer's own words. `belief` cannot be listed, and `revise`,
  `invalidate` and `retire` always wait, and so does a fact filed with
  `--supersedes-rejection`. A `said` rule trusts the caller to pass the reviewer's
  words. An approved item records `decided_by`
  (`policy:<type>:<require>`) and is bound to its content digest like a reviewer's
  approval.
- `kg propose` and `kg bundle` take `--said "..."`: the reviewer's own words when the
  fact is their statement. The words are part of the approved digest, pass the secret
  gate, travel into the episode provenance and name a bundle's source.
- The drain dry run reports `decided_by` for each planned item: the rule, or `reviewer`.

### Changed

- `kg-workspace reject` also rejects an approved item, whoever approved it, until a
  drain claims it. It used to refuse anything but a pending item. The drain now claims
  each item under the workspace lock just before its first write and skips an item
  rejected or changed since it read the queue; an item with a landed fact can no longer
  be rejected. A rejection records `decided_by: reviewer` and drops the approval digest.

## 0.8.0

This release adds precise retirement of wrong facts, keeps the review queue readable
whatever a fact contains, and makes the MCP server's read-only contract explicit.

### Added

- `kg retire GROUP --edge UUID --reason "..."` files one reviewable item that retires the
  named facts. Once approved, the drain marks exactly those edges invalid as of
  `--valid-at` (or the drain time), without a model call. If one edge is missing,
  nothing is retired and the item stays approved.
- `kg duplicates --facts` reports current facts repeated between the same two entities,
  oldest copy first, so the extra copies can be retired.
- Every MCP tool declares itself read-only, non-destructive and idempotent.
- `search_nodes`, `search_memory_facts` and `get_episodes` report the `groups` they
  searched.

### Changed

- An MCP tool call with an argument the tool does not declare is refused, naming the
  argument and the accepted ones. It used to be ignored, so a misspelled `group_id`
  read the default groups.
- With `reranker.provider: openai` and no `reranker.model`, the reranker uses
  `gpt-4.1-mini`. graphiti-core's default, `gpt-4.1-nano`, is retired on 2026-10-23.
- `kg doctor` checks the workspace named by `KG_WORKSPACE_DIR` when it is set, the same
  directory the queue and ledgers use.

- Filing refuses a fact for a group outside `graph.groups` in the library too
  (`workspace.file_facts`, `add_proposal`, `add_bundle`), not only in `kg propose`.
- Filing refusals are all JSON errors with exit `2`: an empty fact and `--op revise`
  or `invalidate` without `--supersedes` used to print plain text and exit `1`.
- `kg ask`, `nodes`, `episodes`, `export` and `duplicates` refuse a group outside the
  allow-list before building any model client, so the refusal no longer needs an API key.
- `kg-ingest` and `kg-workspace drain` report a timeout (exit `3`) or a refusal with its
  exit code instead of a traceback.
- On Neo4j or a single Ladybug file, a missing edge reads `edge not found: <uuid>`, as on
  the other backends.

### Fixed

- A fact containing U+2028, U+2029 or U+0085 no longer makes the review queue unreadable.
  Such a proposal used to break every later `propose`, `pending`, `approve` and `drain`,
  and the same characters in an ingest ledger entry hid it from resume.
- `kg-workspace list`, `rejected`, `approve` and `reject` report an unreadable queue as a
  JSON error with exit `1` instead of a traceback.
- The release audit on a published `main` checks the identity of the newest commit only,
  as its comment intended. It used to walk the whole public history, so every push to
  `main` failed on commits that were already published and cannot change.
- `kg verify` checks invalidation on a single Ladybug file. It used to find no superseded
  facts there (ingestion writes the empty group) and then failed comparing timestamps.

## 0.7.0

This release makes the review queue land exactly what a reviewer approved, dated by
when it happened and traceable to where it came from.

### Breaking

- A proposal is one sentence. A compound proposal exits `4` and lists its sentences;
  file several facts from one source with `kg bundle`, or set
  `workspace.atomic_proposals: false`.
- `kg-workspace approve` binds the approval to a digest of the proposal content.
  Proposals approved by an earlier version are held by the drain until approved again.
- `kg-workspace drain` keeps a proposal whose extraction produced no fact approved and
  reports it as failed, instead of archiving it.
- Rejected proposals move from `pending.jsonl` to `archive.jsonl`.

### Added

- `kg propose --valid-at` and `--learned-at`. The drain dates a fact by when it became
  true and falls back to the time it was queued; corrections carry the same date.
  Future and malformed timestamps exit `2`.
- `kg propose --source SYSTEM --link URL` record where a fact comes from. Both travel
  into the episode provenance. `workspace.require_source: true` refuses a proposal
  without them.
- `kg bundle GROUP --fact ... --fact ...` files several facts from one source as one
  reviewed item. Every fact passes the proposal checks on its own, each lands as its
  own episode, and a partial drain resumes with the facts that have not landed.
- `kg-workspace reject --reason` records why, and `kg-workspace rejected [group]` lists
  rejections. A proposal sharing `workspace.reject_similarity` (default 0.75) of its
  words with a rejected one in the same group exits `5` and prints the rejection and
  its reason; `--supersedes-rejection ID` acknowledges it.
- Proposals carrying an API key, token, private key, credential assignment or IBAN
  shape exit `6` without echoing the value.
- `kg ask` facts carry `source_node_uuid`, `target_node_uuid` and `episodes`;
  `kg edge` lists each episode with the provenance it was ingested under. MCP fact
  results carry `episodes`.
- `kg-ingest` lists records whose extraction produced no fact under `no_facts`.
- `kg-workspace approve` and `reject` exit `2` and name every id they did not decide.

## 0.6.0

### Added

- Episode ingestion retries transient model and database failures with bounded
  exponential backoff. Every attempt reuses a content-derived episode UUID, successful
  writes return and persist canonical episode/node/edge receipts, and exhausted failures
  are appended to a durable failure ledger for reconciliation.
- Staged extraction writes an `accept` / `refuse` / `contested` decision template for
  every fact edge. Promotion refuses unresolved decisions, filters refused facts,
  re-seals the approved snapshot, and records both the source and decision digests.
- `kg-ingest` accepts Markdown, text, JSON, JSONL, and directory trees. Text is split at
  stable paragraph and sentence boundaries before it reaches the model; empty or
  unsupported inputs fail explicitly instead of reporting a zero-record success.
- CLI and MCP retrieval responses include candidate, eligible, returned, and suppressed
  counts plus `recall_may_be_incomplete` when the bounded candidate ceiling was reached.
- OpenAI-compatible local models receive schemas whose nullable properties are present
  in `required`, including nested temporal fields, so constrained decoding emits a key
  with `null` rather than silently omitting it.
- Entity fuzzy-match ties use a stable UUID ordering, independent of
  `PYTHONHASHSEED` and worker process.

### Changed

- **`graphiti-core` is pinned to 0.30.2** for request-scoped FalkorDB routing and the
  indexed edge-search fixes in that release.
- `kg-ingest` splits source bodies above 12,000 characters by default. Pass
  `--max-chars 0` to retain one episode per input record.

## 0.5.0

### Added

- `database.ladybug.layout: per-group` stores each configured group in its own Ladybug
  file inside `database.ladybug.directory`, named by the SHA-256 of the group so no id
  can address a path outside it. Ingest, drain and restore write into the group's
  file; the MCP tools, `kg ask` and the other reads open only the file of the group
  they address. Bearer tokens may be scoped to a subset of groups in this layout, and
  a token scoped to one group never opens another group's file. `single` remains the
  default.
- `kg_mcp.fingerprint.record_embedder`, `recorded_embedder` and `embedder_drift`
  record and check the embedder that wrote a Ladybug file from its path alone, in
  `<file>.embedder.json`. Configured writes also keep this record, and the configured
  drift check reads it.
- `kg_mcp.retrieval.keyword_edge_search_config` and `keyword_node_search_config`
  return the BM25-only search configuration behind `kg ask --keyword` and `kg-demo`.
- `kg_mcp.ladybug.extension_status` reports whether the FTS and VECTOR extensions are
  installed for the running Ladybug engine version, with the command that installs
  them.
- `kg_mcp.ladybug.group_database_path` returns the contained per-group file path.
- `docs/reference.md` lists the library helpers.

### Fixed

- `kg export` on a Ladybug graph exports every record when a named group holds no
  edges.

## 0.4.1

- Use absolute HTTPS URLs for the README logo and demo so both images render in the
  PyPI project description as well as on GitHub.

## 0.4.0

This release makes the review boundary apply to model extraction itself, makes current
facts the safe retrieval default, and hardens the local and HTTP deployment paths.

### Breaking

- `kg ask` and `search_memory_facts` now suppress facts whose `invalid_at` timestamp
  has passed. Use `kg ask --history` or `include_invalidated: true` for an intentional
  historical query.
- Version 2 exports are canonical, atomic, and carry a record count and SHA-256 digest.
  Restore verifies them before opening a writer. Version 1 snapshots remain readable.
- A Ladybug HTTP deployment cannot configure a token for only some groups. Ladybug is
  one embedded graph and cannot enforce that boundary; use a full-graph token or a
  server backend when per-group isolation is required.

### Added

- `kg-ingest INPUT --review-output SNAPSHOT` extracts into a disposable Ladybug graph
  and exports the exact resolved nodes, edges, and episodes for review. The configured
  production graph is never opened. The command prints the restore invocation that
  promotes the reviewed snapshot without running extraction again.
- Streamable HTTP accepts named `server.auth.tokens`, each bound to an enforced group
  list. Multiple tokens may overlap during rotation. The existing `auth.token` and
  `auth.groups` form remains supported.
- Fact retrieval overfetches the configured candidate multiple, applies the selected
  cross encoder after RRF, preserves separate UUIDs when facts have identical text,
  filters on the final score, and returns the score and ranker with each result.
- `llm.api_mode` explicitly selects `responses`, `chat`, or endpoint-based `auto` mode.
  `llm.max_tokens` is enforced as a hard ceiling even when an extraction prompt asks
  the upstream client for a larger output.
- Every Ladybug write path shares a cross-process lock with a configurable timeout,
  including ingest, workspace drain, restore, setup, and review staging.
- `kg-demo` answers against a packaged synthetic graph in one command, without a model
  server or database setup. `kg ask --keyword` and `kg nodes --keyword` provide the
  same model-free retrieval path for an existing graph.
- A Docker image and MCP discovery container workflow validate the packaged server and
  its six-tool read-only surface.
- `server.json` describes the PyPI stdio package for publication in the official MCP
  Registry.

### Fixed

- FalkorDB search removes only a reserved standalone underscore token. Multi-label node
  searches run one compatible query per label and merge UUIDs, avoiding invalid
  RediSearch label expressions while preserving identifiers such as `foo_bar`.
- Export now fails closed and names the record kind when a backend cannot collect it,
  instead of producing a plausible partial snapshot.
- Extraction and restore failures include the operation and exception type, including
  a useful fallback for exceptions with an empty message.
- The release audit checks unpublished commits against the fetched default branch, so
  historical public metadata does not make every later release fail while new private
  author identities remain blocked.
- The release's CLI and demo changes pass the configured Ruff gate.

## 0.3.0

0.2.x could run unattended, but not on the fully local profile: on Ladybug every search
failed, and a running server locked every other command out of the file. This release
makes the embedded backend hold up under the same rules as the server backends, and it
closes the loop that `kg export` opened.

### Breaking

- **graphiti-core is pinned to 0.30.1** (was 0.29.3). Upstream fixes that reach every
  user: node attributes are no longer cleared when no entity type applies, the edge
  reranker shortlist is merged correctly, and Neo4j queries go to the configured
  database. Neo4j Enterprise users with a renamed home database: read the upstream
  0.30.0 notes, queries now target `neo4j` unless `database` is set.
- **Readers open Ladybug read-only and require a prepared database.** `graphiti-local`,
  `kg ask`, `kg export`, `kg verify` and the other read commands no longer take the
  write lock, so an ingest or a drain runs while the server is up. They refuse to open a
  file without the full-text indexes and name the fix. Existing databases: run
  `kg-ladybug-setup --database PATH --apply` once; it creates the missing indexes and
  does not touch the data.
- **A write refuses an embedder change.** The first ingest or restore records the
  embedder for its database in `workspace/embedders.json`. A later `kg-ingest`,
  `kg-workspace drain` or restore with a different `embedder.model` or width exits `2`
  instead of mixing two vector spaces in one graph. To move to a new embedder:
  `kg export`, an empty database, `kg-ingest SNAPSHOT --restore --apply`.
- **`kg` exits `3` when a graph call exceeds `graph.query_timeout_seconds`** (default
  30). The MCP tools return an error object for the same case.

### Added

- `kg-ingest SNAPSHOT --restore [--group G] [--apply]` replays a `kg export` snapshot
  into the configured backend: entity names and facts are re-embedded under the
  configured embedder, nodes are saved before the edges that reference them, and records
  keep their UUIDs, so a second restore updates rather than duplicates. An edge whose
  endpoint is not in the graph is reported as failed, not silently skipped. `--group`
  remaps every record, which is how a Ladybug snapshot lands on FalkorDB or Neo4j.
- `kg duplicates [group ...]` lists entities whose names collide once casing, whitespace
  and punctuation are ignored, with UUIDs and summaries. Read-only; a merge is a
  proposal like any other correction.
- `graph.query_timeout_seconds` bounds every graph call in the CLI, the six MCP tools and
  `kg verify`. A backend that hangs produces an error an agent can read instead of a
  tool call that never returns.
- The MCP server reopens its read-only Ladybug handle when the file changes, so facts
  landed by a drain are served without a restart.
- `server.allowed_hosts` for `streamable-http` behind a reverse proxy: the Host names the
  MCP SDK's DNS-rebinding check accepts. Without it the SDK default applies, which is
  loopback names only on a loopback host and no check elsewhere.
- `kg --version`, and `-H`/`--human` is accepted after the subcommand as well as before
  it (`kg verify --offline -H`).
- `kg doctor` reports the installed versions, the recorded embedder for the configured
  database, and whether a Ladybug file has its extensions and full-text indexes.
- `kg-ladybug-setup --apply` creates the schema and the four full-text indexes as well as
  installing the extensions, so a fresh database answers `kg ask` before anything is
  ingested.

### Fixed

- Every search on a Ladybug graph raised `Binder exception: Table RelatesToNode_ doesn't
  have an index with name edge_name_and_fact` (#1). graphiti-core's Kuzu driver declares
  its full-text indexes but its index builder is a no-op, so they were never created;
  the edgeless graph in the report was a symptom. Read-write opens and the setup command
  create them now, and an empty graph returns no facts.
- `kg-workspace drain` and `kg-ingest` report a refused write or a backend that did not
  open as an error with an exit code instead of a traceback.
- `__version__` reported 0.1.0 whatever the release; it comes from the package metadata.
- The release audit flagged GitHub's own noreply committer identity on the merge commit
  a pull request run checks out, so every pull request failed CI while the same commit
  passed on push. GitHub's noreply identities are treated as share-safe; the check now
  covers committer identities as well as authors.

## 0.2.2

- `kg-ingest` handles `SIGTERM` and `SIGINT`: it finishes the record in flight, closes
  the driver, and reports `interrupted: true` so a re-run continues from the ledger.
  Previously a wrapped `timeout` killed the process mid-write. On the embedded Ladybug
  backend that could leave a partial write the database then refused to reopen
  (`Storage exception: Checksum verification failed, the WAL file is corrupted`), which
  took out every later read as well. This was found by an end-to-end run, not in review.

  A signal cannot save you from `SIGKILL` or a power cut. Take a snapshot with
  `kg export` before a long ingest into an embedded backend.

## 0.2.1

- `kg doctor` gains an `embedding-dim-binding` check. graphiti reads `EMBEDDING_DIM`
  from the environment once, at import time, and uses that constant to build zero
  vectors during search. If anything imports graphiti before the value is set, searches
  are built at the wrong width while the embedder returns the right one, and nothing
  reports it. The check compares the constant graphiti actually resolved against
  `embedder.dimensions`. This matters most on the local profile, where
  `nomic-embed-text` is 768 and graphiti's own default is 1024.
- The export header no longer implies an import command exists; embeddings are omitted
  because they are derived from the text under whichever embedder is in use.

## 0.2.0 — Runs unattended

v0.1.0 was read-first and human-gated, but it assumed a human at the keyboard: output
was decorated text, a refused write still exited 0, configuration errors surfaced as
tracebacks mid-run, and a half-finished ingest could not resume. This release makes the
tool safe to hand to a cron job or an agent.

### Breaking

- **`kg` prints JSON on stdout by default.** Pass `-H`/`--human` for the previous
  reader-friendly output. Failures now go to stderr and never appear on stdout as a
  success-shaped object.
- **`kg propose` enforces the group allow-list.** A fact addressed to a group that
  `graph.groups` does not declare is refused with exit code `2` and is not queued.
  Reads always enforced this; the write path did not.
- **`server.transport: streamable-http` requires `server.auth.token`** (16 characters
  or more). An unauthenticated network transport exposed every configured group.
- **A known embedding model whose width disagrees with `embedder.dimensions` is now a
  configuration error.** For example `nomic-embed-text` with `1536`. The mismatch was
  previously silent and corrupted every embedding it wrote.
- `kg-ingest` and `kg-workspace` also default to JSON and accept `-H`.

### Added

- `kg doctor [--offline]` — preflight for configuration, workspace, backend, LLM and
  embedder. The embedder check calls the live endpoint and compares the real vector
  width against the configured one.
- `kg verify [--offline]` — asserts the six read tools are registered, that no write
  tool is exposed (a negative control), and that live retrieval works. Run it before
  and after any model, config or backend change.
- `kg export [group ...] [--output PATH]` — a backend-independent JSONL snapshot
  written from the graphiti models. Embeddings are omitted because they are derived
  from the text and restoring them under a different model would be silently wrong.
- `reranker:` configuration with `passthrough` (default, no extra model call), `bge`
  (local, `uv sync --extra rerank`), `openai` and `gemini`. Upstream ships these
  cross-encoders; there was previously no way to select one.
- `config/ollama.example.yaml` — a fully local profile: local model, local embedder,
  embedded Ladybug backend, no API key.
- Resumable ingestion: every applied record is recorded in a content-keyed ledger, so
  re-running a file ingests only what has not landed. `--no-resume` ignores the ledger.
- Per-record fault isolation in ingestion: one failing episode no longer costs the
  batch. Failures are reported and set a non-zero exit code. `--fail-fast` restores the
  previous behaviour. `--skip-invalid` tolerates malformed input lines.

### Fixed

- `kg-workspace drain` archived a proposal even when its ingestion did not succeed,
  which lost the proposal. It now archives only what landed and leaves the rest
  approved for the next drain.
- The proposal queue rejected group names that `graph.groups` accepts (it required
  lowercase and disallowed dots). A configurable group is now always proposable.
- `kg doctor` reports the resolved absolute Ladybug path; a relative path is read from
  the working directory, which is rarely what the reader assumes.

## 0.1.0

Initial standalone release: six read-only MCP tools, the `kg` CLI, explicit dry-run
ingestion, and the human-gated proposal queue.
