"""Small YAML configuration model with environment-variable and secret-file expansion."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, PrivateAttr, model_validator

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(:([^}]*))?\}")
# ``${file:/run/secrets/name}`` reads a secret from a file (Docker/systemd credentials).
_FILE_PATTERN = re.compile(r"\$\{file:([^}]*)\}")


def _read_secret_file(raw: str, base: Path | None) -> str:
    """Return one secret file's text without one trailing newline; never echo its content."""
    if not raw.strip():
        raise ValueError("config secret file reference ${file:} names no path")
    path = Path(raw.strip()).expanduser()
    if not path.is_absolute() and base is not None:
        path = base / path
    try:
        text = path.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError(f"config secret file {path} is not UTF-8 text") from None
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise ValueError(f"config secret file {path} cannot be read: {reason}") from None
    for newline in ("\r\n", "\n"):
        if text.endswith(newline):
            return text[: -len(newline)]
    return text


def _expand(value: Any, base: Path | None = None, *, source_paths: list[Path] | None = None) -> Any:
    if isinstance(value, str):

        def replace(match: re.Match[str]) -> str:
            if match.group(1) == "file":
                return match.group(0)  # a secret file reference, read below
            return os.environ.get(match.group(1), match.group(3) or "")

        def replace_file(match: re.Match[str]) -> str:
            if source_paths is not None:
                path = Path(match.group(1).strip()).expanduser()
                source_paths.append(base / path if base and not path.is_absolute() else path)
            return _read_secret_file(match.group(1), base)

        # The secret text is inserted last, so it is never expanded again.
        return _FILE_PATTERN.sub(replace_file, _ENV_PATTERN.sub(replace, value))
    if isinstance(value, dict):
        return {key: _expand(item, base, source_paths=source_paths) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand(item, base, source_paths=source_paths) for item in value]
    return value


GROUP_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")

# Vector width per embedding model. A mismatch between the model's real output and the
# configured width corrupts the graph silently, so a known name that disagrees is fatal.
KNOWN_EMBEDDING_DIMENSIONS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
    "nomic-embed-text": 768,
    "mxbai-embed-large": 1024,
    "all-minilm": 384,
    "bge-m3": 1024,
    "snowflake-arctic-embed": 1024,
}


def embedding_model_base(model: str) -> str:
    """Strip an Ollama-style ``:tag`` so ``nomic-embed-text:latest`` matches its entry."""
    return model.split(":", 1)[0].strip()


class TokenGrant(BaseModel):
    """One bearer token and the graph groups it may read."""

    token: str = Field(min_length=16)
    groups: list[str] = Field(default_factory=list)
    name: str = ""


class AuthConfig(BaseModel):
    """Bearer-token gates for the network transport. Ignored by stdio.

    ``token`` and ``groups`` remain the compact single-token form. ``tokens`` supports
    overlapping credentials so a token can be rotated without an outage.
    """

    token: str = ""
    groups: list[str] = Field(default_factory=list)
    tokens: list[TokenGrant] = Field(default_factory=list)

    def grants(self) -> list[TokenGrant]:
        grants = list(self.tokens)
        if self.token:
            grants.insert(0, TokenGrant(token=self.token, groups=self.groups, name="legacy"))
        return grants

    @model_validator(mode="after")
    def validate_grants(self) -> AuthConfig:
        if self.token and len(self.token) < 16:
            raise ValueError("server.auth.token must be at least 16 characters")
        tokens = [grant.token for grant in self.grants()]
        if len(tokens) != len(set(tokens)):
            raise ValueError("server.auth bearer tokens must be unique")
        return self


class ServerConfig(BaseModel):
    transport: Literal["stdio", "streamable-http"] = "stdio"
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    auth: AuthConfig = Field(default_factory=AuthConfig)
    # Host headers the network transport answers, e.g. ["kg.example.internal:*"]. Behind a
    # reverse proxy the MCP SDK's DNS-rebinding check rejects every request with 421
    # unless the proxied hostname is listed here. Ignored by stdio.
    allowed_hosts: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_network_exposure(self) -> ServerConfig:
        if self.transport != "streamable-http":
            return self
        if not self.auth.grants():
            raise ValueError(
                "server.transport 'streamable-http' requires server.auth.token or "
                "server.auth.tokens; "
                "an unauthenticated network transport exposes every configured group"
            )
        return self


class GraphConfig(BaseModel):
    groups: list[str] = Field(default_factory=lambda: ["main"], min_length=1)
    workspace_dir: str = "./workspace"
    # Upper bound on one graph call. A backend that hangs must fail loudly rather than
    # leave an agent waiting on a tool call it reads as "no context".
    query_timeout_seconds: float = Field(default=30.0, gt=0)
    # An embedded Ladybug graph has one writer. Wait this long for another ingest,
    # restore, drain, or setup command to finish before failing explicitly.
    writer_lock_timeout_seconds: float = Field(default=30.0, gt=0)
    # Retry one episode rather than losing it when an inference endpoint or graph backend
    # fails transiently. A content-derived episode UUID keeps those retries idempotent.
    ingest_max_attempts: int = Field(default=3, ge=1, le=10)
    ingest_retry_base_seconds: float = Field(default=1.0, ge=0, le=60)

    @model_validator(mode="after")
    def validate_groups(self) -> GraphConfig:
        if len(set(self.groups)) != len(self.groups):
            raise ValueError("graph groups must be unique")
        invalid = [group for group in self.groups if not GROUP_PATTERN.fullmatch(group)]
        if invalid:
            raise ValueError(f"invalid graph group: {invalid[0]}")
        return self


# What kind of claim a proposal makes. A belief is an inference; the others rest on a
# record, an event or a live observation, so only they can be approved by a rule.
FACT_TYPES = ("belief", "source-fact", "action-record", "live-finding")


class AutoApproveRule(BaseModel):
    """Approve a new fact at filing when its type and its evidence match.

    ``source-link`` needs ``--source`` and ``--link``: the record is the proof.
    ``said`` needs ``--said``: the words of the person who reviews the queue.
    """

    fact_type: Literal[FACT_TYPES[1:]]  # type: ignore[valid-type]
    require: Literal["source-link", "said"]

    def approves(self, item: dict[str, Any]) -> bool:
        """Whether a new fact of this type carries the evidence this rule requires."""
        if item.get("fact_type") != self.fact_type:
            return False
        if self.require == "said":
            return bool(item.get("said"))
        return bool(item.get("source") and item.get("link"))


class WorkspaceConfig(BaseModel):
    # One sentence per proposal, so a later revise or invalidate replaces exactly one fact.
    # `kg bundle` files several facts of one source under one approval.
    atomic_proposals: bool = True
    # A proposal sharing at least this share of its words with a rejected one in the same
    # group is refused unless it names that rejection with --supersedes-rejection.
    reject_similarity: float = Field(default=0.75, gt=0, le=1)
    # Refuse proposals that name no source system and link to the record.
    require_source: bool = False
    # Empty by default: every proposal waits for a person. An agent's inference (a
    # belief) cannot be listed, and retire, revise and invalidate always wait.
    auto_approve: list[AutoApproveRule] = Field(default_factory=list)


class OpenAIConfig(BaseModel):
    model: str
    api_url: str = "https://api.openai.com/v1"
    api_key: str = ""


class LLMConfig(OpenAIConfig):
    temperature: float | None = None
    max_tokens: int = Field(default=4096, ge=1)
    structured_output_mode: Literal["json_schema", "json_object"] = "json_schema"
    api_mode: Literal["auto", "responses", "chat"] = "auto"
    # Grammar-backed OpenAI-compatible servers commonly omit schema properties that
    # are not listed in ``required``. Keep nullable fields nullable, but require their
    # keys so temporal values such as valid_at/invalid_at cannot disappear silently.
    require_all_schema_properties: bool = True


class EmbedderConfig(OpenAIConfig):
    dimensions: int = Field(default=1536, ge=1)

    @model_validator(mode="after")
    def validate_dimensions(self) -> EmbedderConfig:
        expected = KNOWN_EMBEDDING_DIMENSIONS.get(embedding_model_base(self.model))
        if expected is not None and expected != self.dimensions:
            raise ValueError(
                f"embedder.model '{self.model}' returns {expected}-dimensional vectors "
                f"but embedder.dimensions is {self.dimensions}; "
                "a mismatch corrupts stored embeddings silently"
            )
        return self


class RerankerConfig(BaseModel):
    """Result reranking. 'passthrough' is the default and makes no extra model call."""

    provider: Literal["passthrough", "bge", "openai", "gemini"] = "passthrough"
    model: str = ""
    api_url: str = ""
    api_key: str = ""
    min_score: float = Field(default=0.0, ge=0.0)
    candidate_multiplier: int = Field(default=3, ge=1, le=10)

    @model_validator(mode="after")
    def validate_credentials(self) -> RerankerConfig:
        if self.provider in {"openai", "gemini"} and not self.api_key:
            raise ValueError(f"reranker.provider '{self.provider}' requires reranker.api_key")
        return self


class FalkorConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = Field(default=6379, ge=1, le=65535)
    username: str | None = None
    password: str | None = None


class Neo4jConfig(BaseModel):
    uri: str = "bolt://127.0.0.1:7687"
    username: str = "neo4j"
    password: str = ""


class LadybugConfig(BaseModel):
    """Where the embedded graph lives.

    ``single`` keeps every group in one file at ``path``. ``per-group`` gives each
    configured group its own file inside ``directory``, named by the SHA-256 of the
    group, so a reader bound to one group never opens another group's file.
    """

    path: str = "./workspace/graph.ladybug"
    layout: Literal["single", "per-group"] = "single"
    directory: str = "./workspace/groups"

    def path_for(self, group: str | None = None) -> str:
        """The database file that holds ``group``."""
        if self.layout == "single":
            return self.path
        if not group:
            raise ValueError("the per-group Ladybug layout needs a group to choose a file")
        from kg_mcp.ladybug import group_database_path

        return str(group_database_path(self.directory, group))


class DatabaseConfig(BaseModel):
    provider: Literal["falkordb", "neo4j", "ladybug"] = "falkordb"
    falkordb: FalkorConfig = Field(default_factory=FalkorConfig)
    neo4j: Neo4jConfig = Field(default_factory=Neo4jConfig)
    ladybug: LadybugConfig = Field(default_factory=LadybugConfig)


class Settings(BaseModel):
    _source_paths: list[Path] = PrivateAttr(default_factory=list)
    _database_paths: list[Path] = PrivateAttr(default_factory=list)

    server: ServerConfig = Field(default_factory=ServerConfig)
    graph: GraphConfig = Field(default_factory=GraphConfig)
    workspace: WorkspaceConfig = Field(default_factory=WorkspaceConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    llm: LLMConfig = Field(default_factory=lambda: LLMConfig(model="gpt-6-luna"))
    embedder: EmbedderConfig = Field(
        default_factory=lambda: EmbedderConfig(model="text-embedding-3-small")
    )
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)

    @model_validator(mode="after")
    def validate_auth_scopes(self) -> Settings:
        configured = set(self.graph.groups)
        for grant in self.server.auth.grants():
            forbidden = sorted(set(grant.groups) - configured)
            if forbidden:
                raise ValueError(f"server auth token grants an unconfigured group: {forbidden[0]}")
            if (
                self.database.provider == "ladybug"
                and self.database.ladybug.layout == "single"
                and grant.groups
                and set(grant.groups) != configured
            ):
                raise ValueError(
                    "Ladybug is a single embedded graph and cannot enforce a partial token "
                    "group scope; grant all configured groups, set "
                    "database.ladybug.layout: per-group, or use FalkorDB/Neo4j"
                )
        return self


def config_path(explicit: str | Path | None = None) -> Path:
    raw = (
        explicit
        or os.environ.get("GRAPHITI_LOCAL_CONFIG")
        or os.environ.get("KG_MCP_CONFIG")
        or "config/falkordb.yaml"
    )
    return Path(raw).expanduser().resolve()


def load_config(explicit: str | Path | None = None) -> Settings:
    path = config_path(explicit)
    if not path.is_file():
        raise FileNotFoundError(
            f"configuration not found: {path}; copy one of config/*.example.yaml"
        )
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"configuration root must be a mapping: {path}")
    sources = [path]
    settings = Settings.model_validate(_expand(raw, path.parent, source_paths=sources))
    settings._source_paths = sources
    settings._database_paths = database_paths(settings)
    return settings


def allowed_groups(requested: str | list[str] | None, settings: Settings) -> list[str] | None:
    """Normalize requested groups and enforce the configured allow-list."""
    groups = [requested] if isinstance(requested, str) else requested
    groups = groups or settings.graph.groups
    forbidden = sorted(set(groups) - set(settings.graph.groups))
    if forbidden:
        raise ValueError(f"group is not allowed by configuration: {forbidden[0]}")
    if settings.database.provider == "ladybug":
        return None
    return groups


def per_group_ladybug(settings: Settings) -> bool:
    """Whether each group lives in its own Ladybug file."""
    database = settings.database
    return database.provider == "ladybug" and database.ladybug.layout == "per-group"


def database_paths(settings: Settings) -> list[Path]:
    """All configured embedded files, before a reader selects one group."""
    if settings.database.provider != "ladybug":
        return []
    return [
        Path(settings.database.ladybug.path_for(group)).expanduser()
        for group in settings.graph.groups
    ]


def existing_group_files(settings: Settings) -> list[str]:
    """The configured groups whose per-group Ladybug file has been created."""
    ladybug = settings.database.ladybug
    return [group for group in settings.graph.groups if Path(ladybug.path_for(group)).exists()]


def settings_for_group(settings: Settings, group: str) -> Settings:
    """A view of ``settings`` bound to the one file that holds ``group``.

    With the per-group Ladybug layout every reader and writer goes through this, so the
    rest of the code sees an ordinary single-file graph that contains only that group.
    Any other configuration is returned unchanged.
    """
    if not per_group_ladybug(settings):
        return settings
    allowed_groups(group, settings)
    ladybug = settings.database.ladybug.model_copy(
        update={"path": settings.database.ladybug.path_for(group), "layout": "single"}
    )
    database = settings.database.model_copy(update={"ladybug": ladybug})
    graph = settings.graph.model_copy(update={"groups": [group]})
    scoped = settings.model_copy(update={"database": database, "graph": graph})
    scoped._database_paths = settings._database_paths or database_paths(settings)
    return scoped


def single_group(groups: list[str], settings: Settings) -> str:
    """The one group a per-group Ladybug read addresses, or a refusal naming the choice."""
    if len(groups) != 1:
        raise ValueError(
            "the per-group Ladybug layout reads one group per call; name one of: "
            + ", ".join(groups or settings.graph.groups)
        )
    return groups[0]
