# Command and deployment reference

## What is included

The MCP server registers exactly these tools:

- `search_nodes`
- `search_memory_facts`
- `get_entity_edge`
- `get_episodes`
- `get_episode_entities`
- `get_status`

There are no MCP write, delete, clear, approval, or maintenance tools.

The CLI provides:

```text
kg ask "question" [group ...] [--history]
kg nodes "query" [group ...]
kg episodes [group ...]
kg edge UUID
kg status
kg pending [group]
kg propose GROUP "fact" --type source-fact --provenance "source"
           [--source SYSTEM --link URL] [--valid-at ISO] [--learned-at ISO]
           [--supersedes-rejection ID] [--said "the reviewer's words"]
kg bundle GROUP --fact "fact" --fact "fact" [same options as propose]
kg retire GROUP --edge UUID [--edge UUID] --reason "why" [--valid-at ISO]
          [--source SYSTEM --link URL]
kg retire GROUP --proposal ID --reason "why" [same options]
kg doctor [--offline]
kg export [group ...] [--output PATH]
kg duplicates [group ...] [--facts]
kg verify [--offline]
kg --version
```

`propose` appends to a local JSONL queue. It does not modify the graph. A human
uses `kg-workspace approve`, reviews the dry run from `kg-workspace drain`, and
adds `--apply` only when the proposal is ready.

### Proposals

A proposal is one fact. `--valid-at` says when it became true and `--learned-at` when
it was observed; the drain dates the fact by `--valid-at` and falls back to the time it
was queued. `--source` and `--link` name the system and the record the fact comes from,
and travel with it into the episode provenance that `kg edge` shows. `kg bundle` files
several facts from one source as one item, approved once and drained as one episode per
fact; a partial drain resumes with the facts that have not landed.

Before anything is queued, a proposal passes these checks:

| Exit | Refusal |
| ---- | ------- |
| `2` | unconfigured group, malformed or future timestamp, or a missing `--source`/`--link` when `workspace.require_source` is set |
| `4` | more than one sentence (`workspace.atomic_proposals`, default on) |
| `5` | shares at least `workspace.reject_similarity` (default 0.75) of its words with a rejected proposal in the same group; `--supersedes-rejection ID` acknowledges it |
| `6` | carries an API key, token, private key, credential assignment or IBAN shape; the value is never echoed. Recognized keys include OpenAI, Anthropic, GitHub, GitLab, Slack, AWS (long-term and temporary), Google, Hugging Face, npm, PyPI, Stripe, DigitalOcean, SendGrid and Shopify |

`kg-workspace reject ID --reason "..."` moves the proposal to `archive.jsonl` with its
reason, which the refusal above prints; `kg-workspace rejected [group]` lists them.
`kg-workspace approve` binds the approval to a digest of the proposal content. A
proposal edited after approval is not drained until it is approved again, and the drain
dry run marks it. A proposal whose extraction yields no fact stays approved and is
reported, instead of being archived as landed; `kg-ingest` lists such records under
`no_facts`.

`kg retire` files one reviewable item that names fact edges (the `uuid` that `kg ask`
and `kg edge` print) and why they are no longer true. Once approved, the drain marks
exactly those edges invalid as of `--valid-at` (the drain time if omitted), with no
replacement fact and no model call. If one named edge is not found in the group, nothing
is retired and the item stays approved. `--edge` values are part of the approved digest.

`kg retire GROUP --proposal ID` retracts a proposal that a drain already landed: it
reads the episodes recorded in `archive.jsonl` for that proposal and files a retirement
of the current facts those episodes alone produced. A fact another episode restates is
kept, listed under `kept`, because another source still gives it. The retirement
records `retracts: ID` and is reviewed like any other.

`kg-workspace list --approved [group]` lists approved items still waiting for a drain,
each with who approved it (`reviewer` or the `policy:` rule).
`kg-workspace approve ID --drain` approves and lands in one step; it exits 1 when a
fact does not land, like `drain --apply`.

One drain runs at a time per workspace. A second `kg-workspace drain --apply` started
while one runs returns at once with `busy: "another drain is running"` and exits 0.

```yaml
workspace:
  atomic_proposals: true
  reject_similarity: 0.75
  require_source: false
  auto_approve: []
```

Every proposal waits for a person unless `workspace.auto_approve` lists a rule for it.
A rule approves a new fact at filing when its type and its evidence match:

```yaml
workspace:
  auto_approve:
    - {fact_type: source-fact, require: source-link}   # named --source and --link
    - {fact_type: action-record, require: said}        # the reviewer's own --said words
```

`fact_type` is `source-fact`, `action-record` or `live-finding`; a `belief` (an
inference) cannot be listed. `revise`, `invalidate` and `retire` always wait, whatever
their evidence. A rule's approval records `decided_by: policy:<type>:<require>`, is
bound to the content digest like a reviewer's, and shows in the drain dry run.
A fact filed with `--supersedes-rejection` always waits for a person. A `said` rule
trusts the caller to pass the reviewer's own words, so list it only where the caller is
the reviewer's own session. `kg-workspace reject ID` still stops an approved item until
a drain claims it; a drain claims each item under the workspace lock just before its
first write, and an item with a landed fact can no longer be rejected (retire it).
An item that fails to land with no fact landed goes back to the reviewer: it stays
approved, the next drain retries it, and it can be rejected. A drain that stopped
mid-run leaves its claims behind; the next drain releases claims with no confirmed
or uncertain writes before it starts. A partial retirement keeps its claim and
confirmed progress so it can be retried but cannot be rejected after ending a fact.

## Built for unattended use

Every command prints JSON on stdout and exits non-zero when it refuses, so a cron
job or an agent can consume a result without scraping text or guessing whether a
call succeeded. Add `-H`/`--human` for the reader-friendly form, before or after the
subcommand.

```bash
kg ask "what changed last week" | jq -r '.facts[].fact'

kg propose unconfigured-group "a fact"; echo $?   # 2 — refused, nothing queued
```

Every graph call is bounded by `graph.query_timeout_seconds` (default 30). A backend
that hangs makes `kg` exit `3` with the reason, and an MCP tool return an error object,
instead of an agent waiting on a call that never returns.

Before a run depends on the configuration, prove it:

```bash
kg doctor          # versions, config, workspace, backend, LLM, and a live embedding-width probe
kg verify          # the six read tools, no write tools, and live retrieval
```

`kg doctor` probes the embedder endpoint and fails when the vector width it returns
disagrees with `embedder.dimensions`. That mismatch is otherwise silent, and it
corrupts every embedding it writes. It also compares the configured embedder with the
one recorded by the first write to this database: a model change at the same width is
just as silent, and a later ingest or restore refuses it with exit code `2`.

On the embedded Ladybug backend the readers (`graphiti-local`, `kg ask`, `kg export`,
`kg verify`) open the file read-only, so an ingest or a drain runs while the server is
up, and the server picks up what landed without a restart. All embedded write paths use
the same cross-process lock. They wait up to `graph.writer_lock_timeout_seconds` and
name the active-writer conflict instead of racing the database.

`kg ask` and `search_memory_facts` return current facts by default: a fact whose
`invalid_at` timestamp has passed is suppressed. Use `kg ask --history` or MCP's
`include_invalidated: true` only when historical facts are intentional. Fact results
include their final reranker score, validity timestamps, the selected ranker, and a
count of invalidated candidates that were suppressed.

Every MCP tool is annotated read-only, non-destructive and idempotent, so a client can
run it without asking. A tool call with an argument the tool does not declare is
refused with the argument's name and the accepted ones, instead of being ignored: a
misspelled `group_id` would otherwise read the default groups. `search_nodes`,
`search_memory_facts` and `get_episodes` report the `groups` they searched.

## Backend choices

The [local walkthrough](local-quickstart.md) uses
`config/ollama.example.yaml`: Ollama, a 768-dimension `nomic-embed-text` embedder,
and embedded LadybugDB. All inference endpoints in that example are loopback.

For an existing database service, use `config/falkordb.example.yaml` or
`config/neo4j.example.yaml` and configure its connection and model credentials.
`config/ladybug.example.yaml` pairs embedded storage with a cloud model provider.
These are separate deployment choices; local storage alone does not make inference local.

An embedded database needs its schema, search extensions, and four full-text
indexes before the read-only server opens it. `kg-ladybug-setup --apply` prepares
them explicitly. Opening a reader never installs extensions automatically.
For a database created by 0.2.x, run setup again to add the indexes.

With `database.ladybug.layout: per-group`, each configured group is a separate file in
`database.ladybug.directory`, named `<sha256 of the group>.ladybug`. Ingest, drain and
restore write each record into its group's file, which the first write creates, and
record the embedder beside that file. `kg ask`, `kg nodes`, `kg episodes`, `kg export`
and the MCP search tools read one group per call; `kg status`, `kg edge`,
`get_entity_edge` and `get_status` visit every group file the caller may read. Tokens
may be scoped to a subset of groups in this layout.

### Upgrading an embedded graph

This applies to graphs made with Ladybug 0.19, used by graphiti-local 0.12 and earlier.
Version 0.13 uses Ladybug 0.24. The first time the new version opens the graph for writing
it changes the file, and the old version cannot open it afterwards. The search indexes
have to be rebuilt once, because the new version does not find words with letters such as
ö or é in the old ones. Until that is done, searches stop with an error that names the
setup command.

1. Let any ingest or drain finish and stop the server.
2. With the old version still installed, save a snapshot of every group:

   ```bash
   kg export --output ./before-upgrade.jsonl
   ```

   It holds the entities, facts and episodes without their embeddings;
   [a restore](#portability) computes those again.
3. Upgrade graphiti-local. It now needs Python 3.11 or newer.
4. Install the new extensions and rebuild the search indexes. In the per-group layout, run
   this for each group file:

   ```bash
   kg-ladybug-setup --database "$KG_LADYBUG_PATH" --apply
   ```

   If this is interrupted, run it again.

The upgrade and the embedded graph are tested on Linux amd64 only. Ladybug also offers its
extensions for Linux arm64, macOS and Windows amd64, but setup is untested there. On
Windows, crashes of the full-text extension were reported for Ladybug 0.21
([report](https://github.com/LadybugDB/ladybug/issues/1249)) and the report is still open,
so do not rely on Windows yet. There are no extensions for Windows arm64 or for Alpine and
other musl systems.

### After a writer was killed

An ingest, restore or drain that is killed (`SIGKILL` or a crash) does not close
the graph. Every `kg ask` and server request then stops with an error instead of
returning incomplete answers, because the records saved last are missing from the search
indexes. Run `kg-ladybug-setup --database PATH --apply` to rebuild them; the next ingest,
restore or drain does the same by itself. A running server then answers again without a
restart. While a writer is still running, readers keep
working, but a search may not find the newest records until the writer has finished. A
request at the very moment the writer saves its file can be asked to try again.

If the error says that the write-ahead log cannot be read, the graph does not open at all.
Ladybug 0.19 left such a log when it was killed while saving embeddings of about 512
numbers or more. To get the graph back:

1. Stop every program that uses the graph.
2. Copy `graph.ladybug` and `graph.ladybug.wal` together to another folder.
3. Rename `graph.ladybug.wal` to `graph.ladybug.wal.broken`. Keep it; do not delete it.
4. Run `kg-ladybug-setup --database PATH --apply`.

The graph then opens as of its last checkpoint, usually the last time a writer closed it
normally. Everything saved after that is missing. Ingest that input again with
`--no-resume`, because the resume ledger already lists it as done. To undo the steps, stop
every program again and put both copies back. That also drops what was written since, so
save it with `kg export` first. The steps need a folder you can write to; otherwise use them
on the copies in another folder.

The error gives these steps only when the log is damaged, or when memory ran out while a log
was waiting. In the second case the log can be healthy, so free memory and try again first.
While a program has the graph open for writing, or when that cannot be found out, the error
asks you to wait for that program or to stop it instead. If none is running and the message
stays, the steps above are safe because of the copies.

A graph file may be a link; the log is always kept beside the real file. If an earlier
version left a log beside the link, the error names it instead of opening the graph without
its records.

A power cut is different: one that hits while the database writes a checkpoint can lose
records that were already saved
([open report](https://github.com/LadybugDB/ladybug/issues/2038)). Keep snapshots from
`kg export` for that case.

### Library use

These helpers work from a database path and need no configuration file:

| Name | Purpose |
| --- | --- |
| `kg_mcp.ladybug.build_ladybug_driver(path, read_only=...)` | A graphiti driver on one Ladybug file |
| `kg_mcp.ladybug.group_database_path(directory, group)` | The contained SHA-256 file path for a group or user id |
| `kg_mcp.ladybug.extension_status(path=None)` | `engine_version`, `installed`, `missing`, `ok` and the `fix` command for the FTS and VECTOR extensions of the running engine |
| `kg_mcp.fingerprint.record_embedder(path, model=..., dimensions=...)` | Record the embedder that wrote a file, in `<file>.embedder.json` |
| `kg_mcp.fingerprint.recorded_embedder(path)` | The recorded embedder, or `None` before the first write |
| `kg_mcp.fingerprint.embedder_drift(path, model=..., dimensions=...)` | A refusal message when a different embedder would write, else `None` |
| `kg_mcp.retrieval.keyword_edge_search_config(limit)` | A BM25-only `SearchConfig` for facts; no model call |
| `kg_mcp.retrieval.keyword_node_search_config(limit)` | The same for entities |
| `kg_mcp.write_lock.ladybug_path_lock(path, timeout)` | The cross-process writer lock the CLI uses |

```python
from kg_mcp.ladybug import build_ladybug_driver, extension_status, group_database_path
from kg_mcp.retrieval import keyword_edge_search_config

status = extension_status()
if not status["ok"]:
    raise SystemExit(f"missing {status['missing']}: {status['fix']}")
path = group_database_path("./memory", user_id)
driver = build_ladybug_driver(str(path), read_only=True)
# Graphiti(graph_driver=driver, ...).search_(query, config=keyword_edge_search_config(10))
```

## Explicit ingestion

Ingestion is a separate command and is dry-run by default:

```bash
uv run kg-ingest examples/local_memory_demo.jsonl
uv run kg-ingest examples/local_memory_demo.jsonl --apply
uv run kg-ingest ./docs --domain example --apply
```

Inputs may be UTF-8 JSONL/JSON records, Markdown/text files, or a directory containing
those types. JSON records need `name` and `body`; `domain`, `valid_at`, and `provenance`
are optional. `--domain` supplies the graph group for plain documents. A requested
domain must be in `graph.groups`. Bodies split at stable paragraph/sentence boundaries
above 12,000 characters; choose another bound with `--max-chars`, or pass `0` to keep
one episode per source record. Empty and unsupported inputs fail explicitly.

Ingestion is resumable. Each applied record is written to a content-keyed ledger in
the workspace, so re-running the same file ingests only what has not landed yet
instead of duplicating it. Each record has a content-derived episode UUID. Transient
model and backend errors, including rate limits and quota answers (HTTP 429,
`RESOURCE_EXHAUSTED`, overloaded), retry with bounded backoff. An answer the model cut
off at `llm.max_tokens` is not retried, since the same request is cut off again; the
failure says to raise `llm.max_tokens` or split the episode. A record that still fails is
isolated and reported, the rest of the batch lands, and the command exits non-zero.
`ingest-receipts.jsonl` records canonical episode ids and node/edge counts;
`ingest-failures.jsonl` records exhausted attempts for reconciliation. Use
`--no-resume` to ignore the ledger and `--fail-fast` to stop after the first exhausted
record.

To inspect model extraction before it reaches the configured graph, stage it:

```bash
kg-ingest notes.jsonl --review-output ./review.jsonl
# inspect the entity_node, entity_edge, and episodic records in review.jsonl
# edit review.jsonl.review.jsonl: review -> accept, refuse, or contested
kg-ingest ./review.jsonl --restore \
  --review-decisions ./review.jsonl.review.jsonl \
  --approved-output ./review.approved.jsonl --group team-a --apply
```

The first command creates a disposable embedded graph, runs extraction there, exports
the exact resolved records, and removes the temporary database. It never opens the
configured production backend. One review snapshot accepts one domain so its promotion
target remains explicit. The decision file names the source snapshot digest and one
typed decision per fact. Staging and template creation require fresh output filenames;
existing snapshots and decisions are preserved so staging again cannot reset a review.
Promotion refuses missing, `review`, or `contested` rows,
drops refused fact edges, updates episode provenance lists, and writes a new canonical
snapshot carrying source and decision digests. The printed `promote` command restores
that sealed result without running extraction again.

`SIGTERM` and `SIGINT` stop it at a record boundary rather than mid-write: it finishes
the record in flight, closes the driver, and reports `interrupted`. This matters when a
cron job wraps the run in a `timeout` — extraction is slow on a local model, and a
process killed mid-write can leave an embedded backend with a partial write it refuses
to reopen. A signal cannot help against `SIGKILL` or a power cut, so take a snapshot
with `kg export` before a long ingest into an embedded backend.

## Portability

```bash
kg export                                    # every group, to a timestamped JSONL file
kg export example --output ./snapshot.jsonl  # a named group to a chosen path
```

The snapshot is written atomically from the graphiti models rather than backend rows,
so it is readable whichever backend produced it. Version 2 snapshots carry a record
count and SHA-256 digest; restore verifies both before opening a writable graph. Export
fails closed if any record kind cannot be collected. Version 1 snapshots remain
readable. Embeddings are omitted deliberately: they are derived from the text, and a
vector restored under a different embedding model would be silently wrong.

```bash
kg-ingest ./snapshot.jsonl --restore                    # dry run: what would land where
kg-ingest ./snapshot.jsonl --restore --apply            # replay into the configured backend
kg-ingest ./snapshot.jsonl --restore --group team-a --apply   # remap every record to one group
```

A restore re-embeds every entity name and fact under the configured embedder and saves
nodes before the edges that reference them. Records keep their UUIDs, so restoring the
same snapshot twice updates rather than duplicates. This is also the path from one
backend to another, and the path to a new embedder: export, point the configuration at
an empty database, restore.

```bash
kg duplicates            # entities whose names collide once casing and punctuation are ignored
kg duplicates --facts    # current facts repeated between the same two entities
```

Graphiti resolves duplicates by embedding similarity, so `ACME Corp` and `acme corp.`
can end up as two entities. The report shows what split; a merge is a proposal like any
other correction. For a repeated fact, `kg retire` with the extra copies' UUIDs removes
them from current answers.

## Safety model

- Graphiti telemetry is disabled before its package is imported.
- HTTP defaults to loopback; stdio is the example default.
- The `streamable-http` transport refuses to start without a bearer token. The compact
  `server.auth.token` form remains supported; `server.auth.tokens` binds named,
  overlapping tokens to group lists for least-privilege access and zero-downtime
  rotation. Every MCP tool enforces the authenticated token's group scope. Ladybug
  rejects partial scopes because one embedded graph cannot isolate them. stdio is a
  private pipe; a network port is reachable by anything that can open it.
- Behind a reverse proxy, `server.allowed_hosts` lists the Host names the MCP SDK's
  DNS-rebinding check accepts (`["kg.example.internal:*"]`). Without it the SDK default
  applies: loopback names only on a loopback host, no check elsewhere.
- Configured graph groups form an access allow-list, enforced on reads *and* on
  `kg propose`. A fact addressed to an unconfigured group is refused, not queued.
- Credentials stay out of the config file: `${NAME}` or `${NAME:default}` reads an
  environment variable, and `${file:/run/secrets/openai_key}` reads a Docker or systemd
  secret file at load time (one trailing newline stripped; a relative path resolves
  against the config file's directory). A missing or unreadable file stops loading with
  an error that names the path, never the content.
- MCP cannot write or delete.
- Ingestion requires an explicit command and `--apply`.
- Proposal approval and application are separate human actions.
- `kg-workspace drain` archives a proposal only after it actually lands. A failed
  ingest leaves it approved so the next drain retries it.

## Retrieval and model controls

`reranker.candidate_multiplier` controls how many RRF candidates reach the configured
cross encoder, and `reranker.min_score` filters only its final scores. Equal fact text
does not collapse distinct edge UUIDs. `passthrough` keeps the original order without
an extra model call. CLI and MCP search payloads include a `retrieval` object with the
requested limit, candidate ceiling, candidates seen, eligible and returned counts, and
`recall_may_be_incomplete`. The flag is true whenever the upstream candidate ceiling
was reached, so an empty or short filtered result cannot masquerade as exhaustive.

FalkorDB queries remove only a standalone `_` token, which RediSearch reserves, and a
multi-label node search fans out by label before merging UUIDs. Identifiers such as
`foo_bar` are unchanged.

With `reranker.provider: openai` and no `reranker.model`, the reranker uses
`gpt-6-luna`, as do extraction defaults and the hosted example configurations.
GPT-4.1 mini retires on 2027-01-14. The Luna reranker requests a numeric relevance
score from 0 to 100, normalized to [0, 1], rather than log probabilities; incomplete
or malformed scores raise an error. Explicit other model names retain core's
legacy reranking protocol. Luna extraction uses reasoning effort `none`, omits
temperature, and preserves the configured output ceiling in both API modes.
These adapters follow [upstream #2275](https://github.com/getzep/graphiti/pull/2275);
transport tests establish request compatibility, not paid-provider quality or latency.

`llm.max_tokens` is a hard output ceiling for every extraction call, including an
upstream prompt that requests a larger budget. `llm.api_mode` selects `responses`,
`chat`, or `auto`; `auto` uses Responses on the official OpenAI endpoint and Chat
Completions for compatible endpoints. Set it explicitly for a proxy whose URL does
not reveal which API family it implements. For grammar-backed compatible endpoints,
`llm.require_all_schema_properties` defaults to true: nullable schema fields remain
nullable but their keys are required, preventing temporal keys from vanishing during
constrained decoding.

Run the release gate before sharing:

```bash
uv run ruff check .
uv run pytest
uv run python scripts/release_audit.py .
```

See [PRIVACY.md](../PRIVACY.md), [SECURITY.md](../SECURITY.md), and
[UPSTREAM.md](../UPSTREAM.md) for the deployment and provenance boundaries.

For a directory evaluation container, see [MCP discovery container](container.md).

## Related tools

The propose/approve/drain boundary here is one instance of a pattern used across a few
sibling projects:

- [agent-approval-gate](https://github.com/renezander030/agent-approval-gate) — the same
  draft/validate/approve boundary as a standalone pattern, without a graph behind it.
- [skillgate](https://github.com/renezander030/skillgate) — deterministic finish-line
  gates for agent output, the check that runs before something ships.
- [action-mcp-test](https://github.com/renezander030/action-mcp-test) — a GitHub Action
  that tests MCP servers in CI for protocol compliance and schema validation.
- [agentic-task-system](https://github.com/renezander030/agentic-task-system) — a task
  layer for agent context that can read this graph over the same `kg` CLI.

## Damaged embedder metadata

An existing embedder record must be valid JSON with a nonempty model name and a
positive integer dimension count. Workspace and sidecar identities must agree.
Invalid records stop ingestion and restoration
before the graph opens; `kg doctor` reports the record as failed. Restore the record
from a trusted backup that identifies the model used for the stored vectors before
writing again. The command leaves the damaged file unchanged. An absent record is
still allowed for a new graph.

## License

Apache-2.0.


## Input and report safeguards

`kg episodes --limit N` and MCP `get_episodes(max_episodes=N)` select N episodes across all
requested groups, with chronological output. Ties are ordered stably among fetched episodes;
when a group has more equal-time episodes than the limit, the database selects which copies are
fetched. `kg episodes --limit 0` exits 2 with "episode limit must be a positive integer"; 0.13.0
returned an empty list. Group-spanning reports preserve equal UUIDs from distinct groups. Fact
duplicate clusters require equal groups and endpoint UUIDs; entity and fact names retain Unicode
letters, digits and vowel marks, with canonical normalization before comparison. Names with two
Latin letters (a-z) or digits keep distinct similarity-index entries. This does not change which
entities are merged: the pinned core skips fuzzy matching for every two-character name.

Import `valid_at` values must be ISO dates or timestamps, or null. Validation runs before a dry
run and before graph access. Omitted values and null still use the import time. Empty text, 0,
false, [] and {} used to mean import time and are now refused; leave the field out or use null.
JSONL `--skip-invalid` skips records with invalid dates just as it skips other malformed
records. Valid inputs retain their existing resume keys.

Snapshots require non-empty text UUIDs and text or null group IDs. Legacy omitted groups and
embedded empty groups remain supported. Review output paths must differ from all inputs,
including symlink and hard-link aliases. Home-directory paths are expanded before comparison. Directory protection follows import discovery, allowing repeated outputs in hidden folders that import skips. Extraction checks source documents, configuration and
secret files before starting, including its generated decision output. Graph exports and restore promotion snapshots also
protect configuration, secret files and every configured group's embedded database file, even when reading a single group. The pinned engine's `.wal`, `.wal.checkpoint`, `.shadow`, `.tmp`, `.pinned.tmp`, `.checkpoint.intent.lock` and `.checkpoint.apply.lock` sidecars are protected too. A queue row that is not a JSON
object also stops `kg ask`, `kg pending` and `kg propose`, as well as decision rewrites, with
the file and line named; preserve the file and repair that row before retrying.

Approved proposals with an invalid date or a removed group, including retirements, fail individually during drain and release their claims if they have no confirmed or uncertain writes; following valid proposals can still land. A retirement that encounters an invalid value while writing reports confirmed retired facts, facts already invalid and any write whose result is uncertain; it remains in the queue with its claim when a write has occurred or is uncertain. Its final archive retains facts retired by earlier attempts instead of classifying them as already invalid.
