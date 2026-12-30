from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import codejoule  # noqa: E402


ROOT = Path(__file__).resolve().parent.parent


def test_detects_all_major_pandas_rules():
    findings = codejoule.analyze_file(ROOT / "sample_pandas_wasteful.py")
    ids = {f.rule_id for f in findings}
    assert {"CJ001", "CJ002", "CJ003", "CJ004", "CJ006", "CJ007"}.issubset(ids)
    metrics = codejoule.compute_metrics(findings)
    assert metrics["waste_score"] >= 60
    assert metrics["grade"] == "HIGH WASTE"


def test_detects_nested_loop_in_wasteful_demo():
    findings = codejoule.analyze_file(ROOT / "demo_wasteful.py")
    ids = {f.rule_id for f in findings}
    assert "CJ005" in ids
    assert "CJ006" in ids


def test_optimized_demo_scores_clean():
    findings = codejoule.analyze_file(ROOT / "demo_optimized.py")
    assert findings == []
    metrics = codejoule.compute_metrics(findings)
    assert metrics["waste_score"] == 0
    assert metrics["grade"] == "CLEAN"


def test_json_cli_and_fail_above(capsys):
    rc = codejoule.main([str(ROOT / "sample_pandas_wasteful.py"), "--json", "--fail-above", "50"])
    assert rc == 1
    out = capsys.readouterr().out
    data = json.loads(out)
    assert data["metrics"]["total_findings"] >= 6


def test_html_report_written(tmp_path):
    report_path = tmp_path / "report.html"
    rc = codejoule.main([str(ROOT / "sample_pandas_wasteful.py"), "--html", str(report_path)])
    assert rc == 0
    content = report_path.read_text(encoding="utf-8")
    assert "CodeJoule" in content
    assert "CJ001" in content
    assert "India" in content
