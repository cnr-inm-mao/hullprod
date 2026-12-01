"""CLI execution policy, independent of optional CAD dependencies."""

import pytest

from hullprod import cli


def test_serial_default_and_explicit_parallel_counts(monkeypatch):
    monkeypatch.setattr(cli, "_automatic_worker_count", lambda: 8)
    parser = cli.build_parser()
    assert parser.parse_args(["hull.iges"]).workers == 1
    assert parser.parse_args(["hull.iges", "--parallel"]).workers == 8
    assert parser.parse_args(["assess", "hull.iges", "--parallel", "--quiet"]).workers == 8
    assert parser.parse_args(["hull.iges", "--parallel", "4"]).workers == 4
    assert parser.parse_args(["hull.iges", "--parallel=1"]).workers == 1


@pytest.mark.parametrize("value", ["0", "-1", "62", "1.5", "auto"])
def test_invalid_parallel_count_is_a_usage_error(value, capsys):
    with pytest.raises(SystemExit) as error:
        cli.build_parser().parse_args(["hull.iges", "--parallel", value])
    assert error.value.code == 2
    assert "--parallel requires an integer" in capsys.readouterr().err


def test_workers_is_not_a_second_cli_option(capsys):
    with pytest.raises(SystemExit) as error:
        cli.build_parser().parse_args(["hull.iges", "--workers", "4"])
    assert error.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


@pytest.mark.parametrize("count, expected", [(8, 8), (128, 61), (None, 1)])
def test_automatic_count_uses_process_limit_when_available(monkeypatch, count, expected):
    monkeypatch.setattr(cli.os, "process_cpu_count", lambda: count, raising=False)
    assert cli._automatic_worker_count() == expected


def test_automatic_count_affinity_and_legacy_fallback(monkeypatch):
    monkeypatch.delattr(cli.os, "process_cpu_count", raising=False)
    monkeypatch.setattr(cli.os, "sched_getaffinity", lambda _: {2, 3}, raising=False)
    monkeypatch.setattr(cli.os, "cpu_count", lambda: 8)
    assert cli._automatic_worker_count() == 2
    monkeypatch.delattr(cli.os, "sched_getaffinity")
    assert cli._automatic_worker_count() == 8
    monkeypatch.setattr(cli.os, "cpu_count", lambda: None)
    assert cli._automatic_worker_count() == 1


def test_affinity_query_failure_uses_cpu_count(monkeypatch):
    monkeypatch.delattr(cli.os, "process_cpu_count", raising=False)
    def denied(_):
        raise OSError("affinity unavailable")
    monkeypatch.setattr(cli.os, "sched_getaffinity", denied, raising=False)
    monkeypatch.setattr(cli.os, "cpu_count", lambda: 4)
    assert cli._automatic_worker_count() == 4
