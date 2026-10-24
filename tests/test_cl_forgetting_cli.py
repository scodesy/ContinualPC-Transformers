"""Tests for the command line and the public API of the forgetting benchmark."""

import json
import subprocess
import sys

import pytest

import fabricpc.experiments.forgetting_benchmark as package
from fabricpc.experiments.forgetting_benchmark.__main__ import (
    DEMO_SCORES,
    build_demo_result,
    main,
)
from fabricpc.experiments.forgetting_benchmark.reporting import load_result

PACKAGE_NAME = "fabricpc.experiments.forgetting_benchmark"


def metric(result, name, task=None):
    return next(
        m
        for m in result.metrics.all_results()
        if m.name == name and m.task_name == task
    )


class TestDemoResult:
    def test_reproduces_the_task1_numbers(self):
        result = build_demo_result()
        assert metric(result, "acc").value == pytest.approx(0.76)
        assert metric(result, "backward_transfer").value == pytest.approx(-0.135)
        assert metric(result, "forgetting", "A").value == pytest.approx(0.20)
        assert metric(result, "forgetting", "B").value == pytest.approx(0.07)
        assert metric(result, "average_forgetting").value == pytest.approx(0.135)
        assert metric(result, "forward_transfer").value == pytest.approx(0.06)

    def test_matrix_is_the_lower_triangle_of_the_example(self):
        rows = build_demo_result().store.performance_matrix().rows
        assert rows == (
            (0.80, None, None),
            (0.75, 0.85, None),
            (0.60, 0.78, 0.90),
        )

    def test_every_table_entry_is_used_exactly_once(self):
        # One observation per table entry: no unused or doubly used score.
        assert len(build_demo_result().store) == len(DEMO_SCORES)

    def test_metadata_says_it_is_a_demo(self):
        assert build_demo_result().metadata["demo"] is True


class TestMain:
    def test_demo_prints_the_summary(self, capsys):
        assert main(["demo"]) == 0
        out = capsys.readouterr().out
        assert "Forgetting benchmark - metric: accuracy" in out
        assert "average_forgetting" in out
        assert "0.7600" in out  # ACC
        assert "-0.1350" in out  # BWT

    def test_demo_with_out_exports_four_files(self, tmp_path, capsys):
        target = tmp_path / "demo_out"
        assert main(["demo", "--out", str(target)]) == 0
        assert sorted(p.name for p in target.iterdir()) == [
            "metrics.csv",
            "observations.csv",
            "performance_matrix_accuracy.csv",
            "result.json",
        ]
        out = capsys.readouterr().out
        assert "Wrote:" in out
        assert str(target / "result.json") in out

    def test_demo_export_loads_back_as_the_same_result(self, tmp_path):
        main(["demo", "--out", str(tmp_path)])
        loaded = load_result(tmp_path / "result.json")
        assert loaded.to_dict() == build_demo_result().to_dict()

    def test_demo_refuses_to_overwrite_without_the_flag(self, tmp_path, capsys):
        assert main(["demo", "--out", str(tmp_path)]) == 0
        capsys.readouterr()
        assert main(["demo", "--out", str(tmp_path)]) == 1
        captured = capsys.readouterr()
        assert "error:" in captured.err
        assert "overwrite=True" in captured.err
        assert captured.out == ""

    def test_demo_overwrite_flag_replaces_files(self, tmp_path):
        main(["demo", "--out", str(tmp_path)])
        assert main(["demo", "--out", str(tmp_path), "--overwrite"]) == 0

    def test_show_prints_the_same_summary_as_demo(self, tmp_path, capsys):
        main(["demo", "--out", str(tmp_path)])
        demo_out = capsys.readouterr().out.split("\nWrote:")[0]
        assert main(["show", str(tmp_path / "result.json")]) == 0
        assert capsys.readouterr().out == demo_out

    def test_show_missing_file_is_a_clean_error(self, tmp_path, capsys):
        assert main(["show", str(tmp_path / "missing.json")]) == 1
        captured = capsys.readouterr()
        assert captured.err.startswith("error:")
        assert captured.out == ""

    def test_show_rejects_an_edited_file(self, tmp_path, capsys):
        main(["demo", "--out", str(tmp_path)])
        capsys.readouterr()
        path = tmp_path / "result.json"
        data = json.loads(path.read_text())
        data["derived"]["performance_matrix"]["rows"][2][0] = 0.99
        path.write_text(json.dumps(data))
        assert main(["show", str(path)]) == 1
        assert "does not match" in capsys.readouterr().err

    def test_show_rejects_invalid_json(self, tmp_path, capsys):
        path = tmp_path / "result.json"
        path.write_text("{not json")
        assert main(["show", str(path)]) == 1
        assert "not valid JSON" in capsys.readouterr().err

    def test_no_command_is_a_usage_error(self):
        with pytest.raises(SystemExit) as info:
            main([])
        assert info.value.code == 2

    def test_unknown_command_is_a_usage_error(self):
        with pytest.raises(SystemExit) as info:
            main(["frobnicate"])
        assert info.value.code == 2

    def test_overwrite_without_out_is_harmless(self, capsys):
        assert main(["demo", "--overwrite"]) == 0
        assert "Wrote:" not in capsys.readouterr().out


class TestRunAsModule:
    def test_python_dash_m_demo(self):
        done = subprocess.run(
            [sys.executable, "-m", PACKAGE_NAME, "demo"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert done.returncode == 0, done.stderr
        assert "average_forgetting" in done.stdout
        assert "0.7600" in done.stdout

    def test_python_dash_m_without_command_exits_2(self):
        done = subprocess.run(
            [sys.executable, "-m", PACKAGE_NAME],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert done.returncode == 2
        assert "usage" in done.stderr.lower()


class TestPublicApi:
    def test_every_name_in_all_exists(self):
        for name in package.__all__:
            assert hasattr(package, name), name

    def test_all_has_no_duplicates(self):
        assert len(package.__all__) == len(set(package.__all__))

    def test_the_documented_workflow_runs_from_the_package_namespace(self, tmp_path):
        protocol = package.BenchmarkProtocol(
            ("A", "B"), "accuracy", package.Direction.HIGHER_IS_BETTER
        )
        scores = {(1, "A"): 0.9, (2, "A"): 0.7, (2, "B"): 0.8}
        run = package.run_benchmark(
            protocol, lambda s, t, i: i, lambda s, t: scores[(s, t)], 0
        )
        result = package.BenchmarkResult.from_run(run)
        assert "accuracy" in package.format_summary(result)
        paths = package.export_result(result, tmp_path / "run")
        assert package.load_result(paths["result_json"]).to_dict() == result.to_dict()
        assert metric(result, "forgetting", "A").value == pytest.approx(0.2)

    def test_importing_the_package_does_not_load_the_training_adapter(self):
        # The adapter is the only module that touches FabricPC training code, so
        # the package must not pull it in just by being imported.
        code = (
            "import sys; import fabricpc.experiments.forgetting_benchmark;"
            "print('fabricpc.experiments.forgetting_benchmark.adapters' in sys.modules)"
        )
        done = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
        )
        assert done.returncode == 0, done.stderr
        assert done.stdout.strip() == "False"
