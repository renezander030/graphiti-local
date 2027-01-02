![Graphiti Local](https://raw.githubusercontent.com/renezander030/graphiti-local/main/assets/graphiti-local-logo.png)

# Graphiti Local

**Local memory for your agents. You approve what they learn.**

Retrieve project decisions through six read-only MCP tools or the `kg` CLI.
Proposed updates stay in a separate queue until a human approves and applies them.
Ollama handles local inference; embedded LadybugDB stores the graph. No Docker or
cloud API key is needed for the local setup.

![42-second synthetic memory demo](https://raw.githubusercontent.com/renezander030/graphiti-local/main/assets/local-memory-demo.gif)

*Captured output excerpts with pauses condensed. [Measured results and limitations](docs/local-demo-results.md).*

## Requirements and upgrading

- **Python 3.11 or newer.** uv downloads one when your system Python is older.
- **Tested on Linux amd64 only**, not on Mac, Windows or arm Linux.
- **Upgrading an embedded graph from 0.12 or earlier is one-way, so export first.** Version
  0.13 changes the graph file the first time it opens it for writing, and older versions
  cannot open it afterwards. Run `kg export --output ./before-upgrade.jsonl` with the old
  version, upgrade, then run `kg-ladybug-setup --database PATH --apply` once for each graph
  file ([upgrade steps](docs/reference.md#upgrading-an-embedded-graph)).

What changed in each version is in the [changelog](CHANGELOG.md).

## Changes in 0.14.0

- `kg episodes --limit N` and MCP `get_episodes(max_episodes=N)` choose the latest
  N episodes across all selected groups and return them in chronological order.
- Graph reports keep records from different groups even when their UUIDs match.
- Names with two Latin letters (a-z) or digits keep distinct similarity-index entries. This does not change which entities are merged: the pinned core skips fuzzy matching for every two-character name.
- `kg duplicates` and `kg duplicates --facts` recognize Unicode names and canonically
  equivalent spellings; accents and vowel marks remain meaningful. Fact duplicates
  are compared within each group, even when endpoint UUIDs match across groups.
- `kg-ingest` checks `valid_at` before a dry run or opening a graph. Use an ISO date,
  an ISO timestamp or `null`; omitting the field still uses the import time.
- Snapshot review and restore refuse missing or non-text UUIDs and non-text group
  names. Legacy omitted groups and the embedded empty group still work.
- Review output must name a different file from its snapshot and decision inputs,
  including through symbolic links or hard links.
- Queue reads refuse non-object JSON rows with their line number before a decision
  can rewrite the file. Preserve the file and repair the reported row before retrying.
- Searches over several FalkorDB groups rank all candidates together, so the best
  match can come first regardless of the order of the groups. Extra lookups fall
  back with a warning when they fail. Synthetic checks used local model stubs;
  real models, real embeddings, MCP search tools and simultaneous searches over a
  large group remain untested. See the [full results and limits](CHANGELOG.md#falkordb-search-ranking).

## Try it in one command

```bash
uvx --from git+https://github.com/renezander030/graphiti-local kg-demo
```

Answers a question against a small synthetic graph shipped with the package. No Ollama,
no model downloads, no database setup: retrieval runs on keywords alone, so nothing
contacts a model. Ask your own question by passing it as an argument.

This is the read path only. Building a graph from your own text needs extraction, which
needs a model, and that is the full setup below.

## Try it locally

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and
[Ollama](https://docs.ollama.com/quickstart), then start Ollama. Setup downloads
need internet access. Run these commands in bash or zsh:

```bash
git clone https://github.com/renezander030/graphiti-local.git
cd graphiti-local
uv sync --frozen
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
export GRAPHITI_LOCAL_CONFIG="$PWD/config/ollama.example.yaml"
export KG_WORKSPACE_DIR="$PWD/workspace/local-demo"
export KG_LADYBUG_PATH="$KG_WORKSPACE_DIR/graph.ladybug"
uv run --frozen kg-ladybug-setup --database "$KG_LADYBUG_PATH" --apply
uv run --frozen kg doctor
uv run --frozen kg-ingest examples/local_memory_demo.jsonl --apply
uv run --frozen kg ask "Which database does Aurora Analytics use?" example
```

A GPU is recommended: on a CPU alone, the default chat model can hit Ollama's time limit.
Without a GPU, choose a smaller model with `KG_LLM_MODEL` and set Ollama's `num_thread` to
the number of cores it may use ([example](docs/local-quickstart.md#without-a-gpu)).

The synthetic example returns **DuckDB**. Follow the [complete walkthrough](docs/local-quickstart.md)
to propose PostgreSQL, review and apply that update, and retrieve it from an MCP client.
Model extraction can be wrong; inspect the returned facts and validity timestamps.

To review extraction before it touches the configured graph, run
`kg-ingest INPUT --review-output review.jsonl`, inspect the snapshot, and mark every
fact in the generated `review.jsonl.review.jsonl` file as `accept`, `refuse`, or
`contested`. The printed restore command refuses unresolved decisions and promotes a
checksum-sealed snapshot containing accepted facts only. Searches return current facts
by default; `kg ask --history` is the explicit historical view.

`kg-ingest` also accepts a Markdown/text file or a directory tree directly. Large
documents split at stable text boundaries. Transient writes retry with one stable
episode id; `ingest-receipts.jsonl` and `ingest-failures.jsonl` in the workspace show
exactly what landed and what still needs attention.

If an import is killed, the graph still opens with every saved record. Search says when its
indexes need a repair; the next import or `kg-ladybug-setup` does it
([details](docs/reference.md#after-a-writer-was-killed)).

## Multiple users on Ladybug

Give each user a group, and each group its own Ladybug file:

```yaml
graph:
  groups: [alice, bob]
database:
  provider: ladybug
  ladybug:
    layout: per-group          # default: single, one file for every group
    directory: ./workspace/groups
server:
  transport: streamable-http
  auth:
    tokens:
      - {name: alice, token: "${ALICE_TOKEN}", groups: [alice]}
      - {name: bob, token: "${BOB_TOKEN}", groups: [bob]}
```

Each file is named by the SHA-256 of its group, so no group id can point outside the
directory. Reads, `kg ask` and the drain open only the file of the group they address;
a token granted `alice` never opens Bob's file. A read names one group, or the token's
single group is used. For a tenant boundary inside one database server, use FalkorDB
or Neo4j.

## Is it a fit?

Use it for local agent memory with explicit human review. Skip it if you need
agents to write through MCP or want a hosted service without local setup.
FalkorDB and Neo4j are also supported.

- [Setup and MCP configuration](docs/local-quickstart.md)
- [Commands, ingestion, backups, and deployment](docs/reference.md)
- [Privacy](PRIVACY.md) · [Security](SECURITY.md) · [Container discovery](docs/container.md)
- [Report a successful or blocked setup](https://github.com/renezander030/graphiti-local/issues/new?template=setup-result.yml)

If this helps your workflow, star the repository and share your setup result.

Maintained by [René Zander](https://renezander.com/projects/graphiti-local/), who builds context layers for AI agents on temporal knowledge graphs.

Independent community project built on [Graphiti](https://github.com/getzep/graphiti),
not affiliated with or endorsed by Zep. [Apache-2.0](LICENSE).

<!-- mcp-name: io.github.renezander030/graphiti-local -->

## MCP protocol compatibility

Graphiti Local uses the Python MCP v2 SDK and serves the 2025 initialization handshake and 2026-07-28 per-request protocol from the same stdio or authenticated HTTP entry. The six read-only tools, group grants and unknown-argument refusal remain in place. `pytest -q tests/test_protocol_versions.py` checks both actual stdio wires with a dummy graph; no database, model or user configuration is loaded. SDK v2 no longer installs httpx, so Graphiti Local declares it explicitly for graphiti-core and its own existing client code.

The optional `tests/check_conformance.py PATH_TO_OFFICIAL_CONFORMANCE_JS` runner uses only the dummy HTTP fixture and saves separate official-suite reports for both revisions. The full reference suite requests example tool names, prompts and resources that this six-read-tool server does not expose; retain those diagnostic failures rather than treating the aggregate as a product compatibility score.
