import json
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from kg_mcp import ingest
from kg_mcp.config import load_config, settings_for_group
from kg_mcp.export import export_graph, write_snapshot
from kg_mcp.restore import read_snapshot
from kg_mcp.review import apply_review_decisions, create_decision_template


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / "home"
    root.mkdir()
    monkeypatch.setenv("HOME", str(root))
    monkeypatch.chdir(tmp_path)
    config = root / "config.yaml"
    config.write_text(
        "graph:\n  groups: [a, b]\n"
        "database:\n  provider: ladybug\n  ladybug:\n"
        "    layout: per-group\n    directory: ~/graphs\n"
        "llm:\n  model: dummy\n  api_key: ${file:~/key}\n"
    )
    (root / "key").write_text("dummy")
    monkeypatch.setenv("GRAPHITI_LOCAL_CONFIG", "~/config.yaml")
    return root


def source(home, folder=False):
    root = home / "notes" if folder else home
    root.mkdir(exist_ok=True)
    path = root / "notes.jsonl"
    path.write_text('{"name":"Aurora","body":"Uses DuckDB","domain":"a"}\n')
    return path


def run_staging(monkeypatch, path, output):
    monkeypatch.setattr("sys.argv", ["kg-ingest", str(path), "--review-output", str(output)])
    ingest.main()


@pytest.mark.parametrize("folder", [False, True])
@pytest.mark.parametrize("tilde_output", [False, True])
def test_tilde_input_alias_is_refused_before_extraction(home, monkeypatch, folder, tilde_output):
    path = source(home, folder)
    before = path.read_bytes()
    stage = AsyncMock(side_effect=AssertionError("extraction started"))
    monkeypatch.setattr(ingest, "stage_extraction", stage)
    input_path = "~/notes" if folder else "~/notes.jsonl"
    output = "~/" + str(path.relative_to(home)) if tilde_output else str(path)
    with pytest.raises(SystemExit) as exc:
        run_staging(monkeypatch, input_path, output)
    assert exc.value.code == 2
    assert path.read_bytes() == before
    stage.assert_not_called()


@pytest.mark.parametrize("folder", [False, True])
def test_distinct_tilde_output_works_and_hidden_outputs_can_be_reused(home, monkeypatch, folder):
    path = source(home, folder)
    output = home / "notes" / ".kg" / "r.jsonl" if folder else home / "review.jsonl"
    snapshot_before = path.read_bytes()
    calls = []

    async def stage(records, destination, **kwargs):
        assert len(records) == 1
        assert not str(destination).startswith("~")
        calls.append(destination)
        write_snapshot(destination, {"kind": "export", "format_version": 2}, [])
        decisions = create_decision_template(destination)
        return {
            "staged": True,
            "extracted": 1,
            "failed": [],
            "review_snapshot": {"output": str(destination)},
            "review_decisions": decisions,
            "promote": "kg-ingest review --restore",
        }

    monkeypatch.setattr(ingest, "stage_extraction", stage)
    input_path = "~/notes" if folder else "~/notes.jsonl"
    output_path = "~/" + str(output.relative_to(home))
    for _ in range(2):
        run_staging(monkeypatch, input_path, output_path)
    assert len(calls) == 2
    assert path.read_bytes() == snapshot_before
    assert output.exists()
    assert output.with_suffix(output.suffix + ".review.jsonl").exists()
    # The same repeated workflow still protects files that import actually reads.
    with pytest.raises(SystemExit) as exc:
        run_staging(monkeypatch, input_path, path)
    assert exc.value.code == 2
    assert path.read_bytes() == snapshot_before
    assert len(calls) == 2


@pytest.mark.parametrize(
    "suffix",
    [
        "",
        ".wal",
        ".wal.checkpoint",
        ".shadow",
        ".tmp",
        ".pinned.tmp",
        ".checkpoint.intent.lock",
        ".checkpoint.apply.lock",
    ],
)
@pytest.mark.parametrize("command", ["export", "stage", "promotion"])
async def test_all_group_database_files_and_sidecars_stay_protected(
    home, monkeypatch, suffix, command
):
    def no_extraction(*args, **kwargs):
        raise AssertionError("extraction started")

    monkeypatch.setattr("kg_mcp.ladybug.setup_database", no_extraction)
    settings = load_config()
    database = Path(settings.database.ladybug.path_for("b"))
    path = Path(str(database) + suffix)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"dummy database input")
    before = path.read_bytes()
    if command == "export":
        scoped = settings_for_group(settings, "a")
        collect = AsyncMock(side_effect=AssertionError("graph read started"))
        monkeypatch.setattr("kg_mcp.queries.collect", collect)
        with pytest.raises(ValueError, match="export output"):
            await export_graph(None, scoped, ["a"], output=str(path))
        collect.assert_not_called()
    elif command == "stage":
        with pytest.raises(ValueError, match="output"):
            await ingest.stage_extraction(
                [{"name": "Aurora", "body": "Uses DuckDB", "domain": "a"}], path
            )
    else:
        monkeypatch.setattr(
            "sys.argv",
            [
                "kg-ingest",
                str(home / "snapshot.jsonl"),
                "--restore",
                "--review-decisions",
                str(home / "decisions.jsonl"),
                "--approved-output",
                str(path),
            ],
        )
        with pytest.raises(SystemExit) as exc:
            ingest.main()
        assert exc.value.code == 2
    assert path.read_bytes() == before


def make_review(home):
    path = home / "snapshot.jsonl"
    write_snapshot(
        path,
        {"kind": "export", "format_version": 2},
        [{"kind": "entity_edge", "uuid": "e", "fact": "Aurora uses DuckDB"}],
    )
    result = create_decision_template(path)
    decisions = Path(result["output"])
    rows = [json.loads(line) for line in decisions.read_text().splitlines()]
    rows[1]["decision"] = "accept"
    decisions.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path, decisions


def test_template_and_promotion_expand_all_home_paths(home):
    snapshot, decisions = make_review(home)
    template = create_decision_template(Path("~/snapshot.jsonl"), Path("~/other.review.jsonl"))
    assert Path(template["output"]) == home / "other.review.jsonl"
    result = apply_review_decisions(
        Path("~/snapshot.jsonl"), Path("~/snapshot.jsonl.review.jsonl"), Path("~/approved.jsonl")
    )
    assert result["accepted"] == 1
    assert Path(result["output"]) == home / "approved.jsonl"
    assert read_snapshot(Path("~/approved.jsonl"))[1][0]["uuid"] == "e"
    before = snapshot.read_bytes(), decisions.read_bytes()
    with pytest.raises(ValueError, match="output"):
        create_decision_template(snapshot, Path("~/snapshot.jsonl"))
    for output in [Path("~/snapshot.jsonl"), Path("~/snapshot.jsonl.review.jsonl")]:
        with pytest.raises(ValueError, match="restore promotion output"):
            apply_review_decisions(snapshot, decisions, output)
    assert (snapshot.read_bytes(), decisions.read_bytes()) == before


def test_restore_cli_expands_input_decisions_and_distinct_output(home, monkeypatch):
    snapshot, decisions = make_review(home)
    restore = AsyncMock(return_value={"failed": [], "restored": {}})
    monkeypatch.setattr("kg_mcp.restore.restore_snapshot", restore)
    monkeypatch.setattr(
        "sys.argv",
        [
            "kg-ingest",
            "~/snapshot.jsonl",
            "--restore",
            "--review-decisions",
            "~/snapshot.jsonl.review.jsonl",
            "--approved-output",
            "~/approved.jsonl",
        ],
    )
    ingest.main()
    assert restore.call_args.args[0] == home / "approved.jsonl"
    assert snapshot.exists() and decisions.exists()


async def test_export_expands_home_output_and_allows_distinct_nearby_file(home, monkeypatch):
    monkeypatch.setattr("kg_mcp.queries.collect", AsyncMock(return_value=[]))
    result = await export_graph(None, load_config(), ["a"], output="~/export.jsonl")
    assert Path(result["output"]) == home / "export.jsonl"
    assert read_snapshot(home / "export.jsonl")[1] == []


@pytest.mark.parametrize("target", ["config.yaml", "key"])
def test_tilde_promotion_output_preserves_configuration_and_secret(home, monkeypatch, target):
    path = home / target
    before = path.read_bytes()
    writer = Mock(side_effect=AssertionError("promotion started"))
    monkeypatch.setattr("kg_mcp.review.apply_review_decisions", writer)
    monkeypatch.setattr(
        "sys.argv",
        [
            "kg-ingest",
            "~/snapshot.jsonl",
            "--restore",
            "--review-decisions",
            "~/snapshot.review.jsonl",
            "--approved-output",
            "~/" + target,
        ],
    )
    with pytest.raises(SystemExit) as exc:
        ingest.main()
    assert exc.value.code == 2
    assert path.read_bytes() == before
    writer.assert_not_called()


async def test_unrelated_file_beside_database_is_a_valid_output(home, monkeypatch):
    settings = settings_for_group(load_config(), "a")
    database = Path(load_config().database.ladybug.path_for("b"))
    output = Path(str(database) + ".notes.jsonl")
    monkeypatch.setattr("kg_mcp.queries.collect", AsyncMock(return_value=[]))
    result = await export_graph(None, settings, ["a"], output=str(output))
    assert result["output"] == str(output)
    assert output.exists()


@pytest.mark.parametrize("target", ["configured", "actual"])
async def test_derived_settings_protect_actual_and_all_configured_files(home, monkeypatch, target):
    original = load_config()
    scoped = settings_for_group(original, "a")
    actual = home / "disposable.ladybug"
    actual.write_bytes(b"disposable graph")
    database = scoped.database.model_copy(
        update={"ladybug": scoped.database.ladybug.model_copy(update={"path": str(actual)})}
    )
    scoped = scoped.model_copy(update={"database": database})
    configured = Path(original.database.ladybug.path_for("b"))
    configured.parent.mkdir(parents=True, exist_ok=True)
    configured.write_bytes(b"configured graph")
    output = actual if target == "actual" else configured
    before = output.read_bytes()
    collect = AsyncMock(side_effect=AssertionError("graph read started"))
    monkeypatch.setattr("kg_mcp.queries.collect", collect)
    with pytest.raises(ValueError, match="export output"):
        await export_graph(None, scoped, ["a"], output=str(output))
    assert output.read_bytes() == before
    collect.assert_not_called()
