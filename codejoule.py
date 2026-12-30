#!/usr/bin/env python3
"""
CodeJoule v0.1 — Pre-Run Static Energy & Compute-Waste Profiler for Python / ML Scripts.

Unlike runtime trackers (e.g., CodeCarbon, Eco2AI) that measure emissions *after*
execution, CodeJoule shifts left: it inspects Python source code using the built-in
`ast` module *before* full execution, flags CPU/memory-wasting anti-patterns, computes
a 0–100 Waste Score, estimates indicative India-grid CO2 and INR cost impact, and
generates a shareable standalone HTML report.

Zero third-party dependencies — runs 100% offline on Python 3.10+.
"""

from __future__ import annotations

import argparse
import ast
import html
import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional

# Default indicative constants (clearly disclosed as heuristic estimates)
DEFAULT_POWER_WATTS = 35.0          # Typical laptop/light cloud vCPU active draw
INDIA_GRID_KG_CO2_PER_KWH = 0.716   # Indicative India grid emission factor (kg CO2/kWh)
DEFAULT_INR_PER_KWH = 8.0           # Indicative commercial/domestic INR tariff

SEVERITY_WEIGHT = {
    "HIGH": 22,
    "MEDIUM": 12,
    "LOW": 6,
}

# Estimated indicative extra active CPU-seconds per pattern at medium dataset scale
SEVERITY_EST_SECONDS = {
    "HIGH": 18.0,
    "MEDIUM": 6.0,
    "LOW": 1.5,
}


@dataclass
class Finding:
    rule_id: str
    severity: str
    line: int
    file: str
    title: str
    message: str
    suggestion: str
    code_snippet: str = ""


class WasteVisitor(ast.NodeVisitor):
    """AST visitor detecting common Python / Pandas / ML energy-waste anti-patterns."""

    IO_FUNCS = {
        "read_csv",
        "read_excel",
        "read_json",
        "read_parquet",
        "read_sql",
        "read_table",
        "loadtxt",
        "genfromtxt",
        "open",
    }

    ITER_FUNCS = {"iterrows", "iteritems", "itertuples"}

    def __init__(self, filename: str, source_lines: List[str]) -> None:
        self.filename = filename
        self.source_lines = source_lines
        self.loop_depth = 0
        self.findings: List[Finding] = []
        self._seen = set()

    def _snippet(self, lineno: int) -> str:
        if 1 <= lineno <= len(self.source_lines):
            return self.source_lines[lineno - 1].strip()
        return ""

    def _add(
        self,
        rule_id: str,
        severity: str,
        lineno: int,
        title: str,
        message: str,
        suggestion: str,
    ) -> None:
        key = (rule_id, lineno)
        if key in self._seen:
            return
        self._seen.add(key)
        self.findings.append(
            Finding(
                rule_id=rule_id,
                severity=severity,
                line=lineno,
                file=self.filename,
                title=title,
                message=message,
                suggestion=suggestion,
                code_snippet=self._snippet(lineno),
            )
        )

    def _visit_loop(self, node: ast.AST) -> None:
        self.loop_depth += 1
        if self.loop_depth >= 2:
            self._add(
                "CJ005",
                "MEDIUM",
                getattr(node, "lineno", 1),
                "Nested Loop Detected",
                f"Loop nesting depth is {self.loop_depth}, risking O(n^{self.loop_depth}) CPU scaling and high energy draw on larger datasets.",
                "Use hash maps/sets (O(1) lookup), NumPy broadcasting, or Pandas merge/join instead of nested loops.",
            )
        self.generic_visit(node)
        self.loop_depth -= 1

    def visit_For(self, node: ast.For) -> None:
        # Check CJ001 on loop iterator expression directly
        if isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Attribute):
            if node.iter.func.attr in self.ITER_FUNCS:
                attr = node.iter.func.attr
                sev = "HIGH" if attr != "itertuples" else "MEDIUM"
                self._add(
                    "CJ001",
                    sev,
                    node.lineno,
                    f"Row-wise Pandas Iteration (.{attr}())",
                    f"Calling `.{attr}()` executes slow Python-level per-row iteration with heavy object overhead.",
                    "Replace with vectorized Pandas/NumPy column operations (e.g., df['total'] = df['a'] * df['b']) or np.where().",
                )
        self._visit_loop(node)

    def visit_While(self, node: ast.While) -> None:
        self._visit_loop(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if self.loop_depth > 0 and isinstance(node.op, ast.Add):
            # Flag string concatenation heuristic (+= with str/Constant str/JoinedStr)
            if isinstance(node.value, (ast.JoinedStr,)) or (
                isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
            ):
                self._add(
                    "CJ006",
                    "LOW",
                    node.lineno,
                    "String Concatenation in Loop",
                    "Repeated `+=` string concatenation inside a loop allocates a new string object each iteration (O(n^2) memory churn).",
                    "Collect fragments in a list and combine once after the loop with `''.join(parts)`.",
                )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func_name = ""
        if isinstance(node.func, ast.Attribute):
            func_name = node.func.attr
        elif isinstance(node.func, ast.Name):
            func_name = node.func.id

        # CJ001: iterrows/iteritems/itertuples outside For check (e.g., list comprehension or assigned)
        if func_name in self.ITER_FUNCS:
            sev = "HIGH" if func_name != "itertuples" else "MEDIUM"
            self._add(
                "CJ001",
                sev,
                node.lineno,
                f"Row-wise Pandas Iteration (.{func_name}())",
                f"`.{func_name}()` forces row-by-row Python execution instead of vectorized C/NumPy operations.",
                "Use vectorized column expressions, Boolean masking, or groupby aggregations.",
            )

        # CJ002: concat / append inside loop
        if self.loop_depth > 0 and func_name in {"concat", "append"}:
            # Distinguish df.concat / pd.concat / df.append from plain list.append where obvious
            is_pd_concat = func_name == "concat"
            is_likely_df_append = (
                func_name == "append"
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and any(tok in node.func.value.id.lower() for tok in ("df", "frame", "data", "table"))
            )
            if is_pd_concat or is_likely_df_append:
                self._add(
                    "CJ002",
                    "HIGH",
                    node.lineno,
                    f"Repeated DataFrame {func_name}() in Loop",
                    f"Calling `{func_name}()` inside a loop copies the entire structure repeatedly (quadratic time and RAM waste).",
                    "Append chunks/rows to a Python list inside the loop, then call `pd.concat(chunks, ignore_index=True)` once after.",
                )

        # CJ003: File/dataset I/O inside loop
        if self.loop_depth > 0 and func_name in self.IO_FUNCS:
            self._add(
                "CJ003",
                "HIGH",
                node.lineno,
                f"Repeated I/O Call ({func_name}()) in Loop",
                f"Calling `{func_name}()` inside a loop triggers repeated disk reads, parsing overhead, and wasted energy.",
                "Load datasets once before the loop or cache parsed files in memory across iterations.",
            )

        # CJ004: df.apply(..., axis=1)
        if func_name == "apply":
            has_axis_1 = any(
                kw.arg == "axis"
                and (
                    (isinstance(kw.value, ast.Constant) and kw.value.value in (1, "columns"))
                )
                for kw in node.keywords
            )
            if has_axis_1:
                self._add(
                    "CJ004",
                    "MEDIUM",
                    node.lineno,
                    "Row-wise .apply(axis=1)",
                    "Row-wise `.apply(axis=1)` runs a Python callback per row and is often 5x–30x slower than vectorized code.",
                    "Rewrite using vectorized column math, `np.select()`, `np.where()`, or `.map()`.",
                )

        # CJ007: redundant .copy() inside loop
        if self.loop_depth > 0 and func_name == "copy":
            self._add(
                "CJ007",
                "LOW",
                node.lineno,
                "Repeated .copy() Inside Loop",
                "Cloning objects/DataFrames inside a loop multiplies memory allocations and garbage-collection overhead.",
                "Move `.copy()` outside the loop or operate on slices/views directly where safe.",
            )

        self.generic_visit(node)


def analyze_file(path: Path) -> List[Finding]:
    source = path.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(source, filename=str(path))
    visitor = WasteVisitor(str(path), source.splitlines())
    visitor.visit(tree)
    return sorted(visitor.findings, key=lambda f: (f.line, f.rule_id))


def collect_python_files(target: Path) -> List[Path]:
    if target.is_file() and target.suffix == ".py":
        return [target]
    if target.is_dir():
        return sorted(
            p for p in target.rglob("*.py")
            if "__pycache__" not in p.parts and ".venv" not in p.parts
        )
    raise FileNotFoundError(f"No Python file or directory found at: {target}")


def compute_metrics(findings: List[Finding], watts: float = DEFAULT_POWER_WATTS) -> dict:
    counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
    raw_score = 0
    est_extra_seconds = 0.0

    for f in findings:
        counts[f.severity] = counts.get(f.severity, 0) + 1
        raw_score += SEVERITY_WEIGHT.get(f.severity, 0)
        est_extra_seconds += SEVERITY_EST_SECONDS.get(f.severity, 0.0)

    waste_score = min(100, raw_score)
    if waste_score == 0:
        grade = "CLEAN"
    elif waste_score < 25:
        grade = "LOW WASTE"
    elif waste_score < 60:
        grade = "MODERATE WASTE"
    else:
        grade = "HIGH WASTE"

    est_wh = (watts * est_extra_seconds) / 3600.0
    est_kwh = est_wh / 1000.0
    # Scaled monthly impact assuming ~500 script runs/month (team/CI/student batch runs)
    monthly_runs = 500
    monthly_kwh = est_kwh * monthly_runs
    monthly_co2_kg = monthly_kwh * INDIA_GRID_KG_CO2_PER_KWH
    monthly_inr = monthly_kwh * DEFAULT_INR_PER_KWH

    return {
        "waste_score": waste_score,
        "grade": grade,
        "finding_counts": counts,
        "total_findings": len(findings),
        "assumptions": {
            "active_power_watts": watts,
            "india_grid_kg_co2_per_kwh": INDIA_GRID_KG_CO2_PER_KWH,
            "inr_per_kwh": DEFAULT_INR_PER_KWH,
            "monthly_runs_projection": monthly_runs,
        },
        "estimated_per_run": {
            "extra_cpu_seconds": round(est_extra_seconds, 2),
            "extra_energy_wh": round(est_wh, 4),
        },
        "estimated_monthly_at_500_runs": {
            "extra_energy_kwh": round(monthly_kwh, 4),
            "extra_co2_kg": round(monthly_co2_kg, 4),
            "extra_cost_inr": round(monthly_inr, 2),
        },
    }


def run_benchmark_script(script_path: Path) -> dict:
    """Execute a script in an isolated subprocess measuring wall time & peak memory via tracemalloc."""
    wrapper = (
        "import json, runpy, time, tracemalloc; "
        "tracemalloc.start(); t0 = time.perf_counter(); "
        f"runpy.run_path({str(script_path.resolve())!r}, run_name='__main__'); "
        "elapsed = time.perf_counter() - t0; "
        "_, peak = tracemalloc.get_traced_memory(); tracemalloc.stop(); "
        "print('__CJ_BENCH__' + json.dumps({'seconds': elapsed, 'peak_kb': peak / 1024.0}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", wrapper],
        capture_output=True,
        text=True,
        check=True,
    )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("__CJ_BENCH__"):
            return json.loads(line.replace("__CJ_BENCH__", "", 1))
    raise RuntimeError(f"Benchmark marker missing when running {script_path}")


def generate_html_report(target: str, findings: List[Finding], metrics: dict, bench: Optional[dict] = None) -> str:
    grade_color = {
        "CLEAN": "#15803d",
        "LOW WASTE": "#0369a1",
        "MODERATE WASTE": "#b45309",
        "HIGH WASTE": "#b91c1c",
    }.get(metrics["grade"], "#1f2937")

    rows_html = []
    for f in findings:
        badge_bg = {"HIGH": "#fee2e2", "MEDIUM": "#fef3c7", "LOW": "#e0f2fe"}.get(f.severity, "#f3f4f6")
        badge_fg = {"HIGH": "#991b1b", "MEDIUM": "#92400e", "LOW": "#075985"}.get(f.severity, "#374151")
        rows_html.append(
            f"""
            <tr>
              <td><span class="badge" style="background:{badge_bg};color:{badge_fg}">{html.escape(f.severity)}</span></td>
              <td><code>{html.escape(f.rule_id)}</code></td>
              <td>{html.escape(Path(f.file).name)}:{f.line}</td>
              <td>
                <strong>{html.escape(f.title)}</strong><br/>
                <span class="muted">{html.escape(f.message)}</span>
                {f'<pre class="snippet">{html.escape(f.code_snippet)}</pre>' if f.code_snippet else ''}
              </td>
              <td>{html.escape(f.suggestion)}</td>
            </tr>"""
        )

    findings_block = (
        f"""
        <table>
          <thead>
            <tr><th>Severity</th><th>Rule</th><th>Location</th><th>Issue Detected</th><th>Recommended Fix</th></tr>
          </thead>
          <tbody>{''.join(rows_html)}</tbody>
        </table>"""
        if findings
        else '<div class="clean-box">No energy-waste anti-patterns detected. Nice clean code!</div>'
    )

    bench_block = ""
    if bench:
        speedup = bench["wasteful"]["seconds"] / max(bench["optimized"]["seconds"], 1e-9)
        mem_drop = (
            (1.0 - bench["optimized"]["peak_kb"] / max(bench["wasteful"]["peak_kb"], 1e-9)) * 100.0
        )
        bench_block = f"""
        <section class="card">
          <h2>Measured Before / After Benchmark</h2>
          <div class="grid">
            <div class="stat"><div class="label">Wasteful Runtime</div><div class="val">{bench['wasteful']['seconds']*1000:.1f} ms</div></div>
            <div class="stat"><div class="label">Optimized Runtime</div><div class="val" style="color:#15803d">{bench['optimized']['seconds']*1000:.1f} ms</div></div>
            <div class="stat"><div class="label">Measured Speedup</div><div class="val" style="color:#1b365d">{speedup:.1f}&times;</div></div>
            <div class="stat"><div class="label">Peak Memory Change</div><div class="val" style="color:#15803d">{mem_drop:+.1f}%</div></div>
          </div>
        </section>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>CodeJoule Report — {html.escape(Path(target).name)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; padding: 28px; background: #f8fafc; color: #0f172a; }}
  .wrap {{ max-width: 1120px; margin: 0 auto; }}
  header {{ background: #1b365d; color: #fff; padding: 22px 26px; border-radius: 12px; margin-bottom: 18px; display: flex; justify-content: space-between; align-items: center; }}
  header h1 {{ margin: 0 0 4px 0; font-size: 24px; letter-spacing: 0.2px; }}
  header p {{ margin: 0; font-size: 13px; opacity: 0.88; }}
  .score-pill {{ background: #fff; color: {grade_color}; border-radius: 10px; padding: 10px 18px; text-align: center; min-width: 130px; }}
  .score-pill .num {{ font-size: 28px; font-weight: 800; line-height: 1; }}
  .score-pill .lbl {{ font-size: 11px; font-weight: 700; margin-top: 4px; letter-spacing: 0.5px; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 18px 22px; margin-bottom: 16px; }}
  h2 {{ margin: 0 0 12px 0; font-size: 16px; color: #1b365d; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; }}
  .stat {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px 14px; }}
  .stat .label {{ font-size: 11.5px; color: #475569; margin-bottom: 4px; }}
  .stat .val {{ font-size: 21px; font-weight: 700; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 10px 9px; border-bottom: 1px solid #e2e8f0; vertical-align: top; }}
  th {{ background: #f1f5f9; color: #1e293b; font-size: 12px; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }}
  .muted {{ color: #475569; font-size: 12px; }}
  .snippet {{ background: #0f172a; color: #e2e8f0; padding: 6px 8px; border-radius: 6px; font-size: 11.5px; overflow-x: auto; margin: 6px 0 0 0; }}
  .clean-box {{ background: #dcfce7; color: #166534; padding: 14px 16px; border-radius: 8px; font-weight: 600; }}
  footer {{ text-align: center; font-size: 11.5px; color: #64748b; margin-top: 12px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>CodeJoule — Pre-Run Energy-Waste Report</h1>
      <p>Target: {html.escape(target)} &nbsp;&middot;&nbsp; Generated: {datetime.now().strftime("%Y-%m-%d %H:%M")} &nbsp;&middot;&nbsp; Static AST Analysis (100% Offline)</p>
    </div>
    <div class="score-pill">
      <div class="num">{metrics['waste_score']}/100</div>
      <div class="lbl">{html.escape(metrics['grade'])}</div>
    </div>
  </header>

  <section class="card">
    <h2>Summary &amp; Indicative India-Grid Impact</h2>
    <div class="grid">
      <div class="stat"><div class="label">Findings (H / M / L)</div><div class="val">{metrics['finding_counts']['HIGH']} / {metrics['finding_counts']['MEDIUM']} / {metrics['finding_counts']['LOW']}</div></div>
      <div class="stat"><div class="label">Est. Extra CPU / Run</div><div class="val">{metrics['estimated_per_run']['extra_cpu_seconds']} s</div></div>
      <div class="stat"><div class="label">Est. CO&#8322; / 500 Runs</div><div class="val">{metrics['estimated_monthly_at_500_runs']['extra_co2_kg']:.4f} kg</div></div>
      <div class="stat"><div class="label">Est. Power Cost / 500 Runs</div><div class="val">&#8377;{metrics['estimated_monthly_at_500_runs']['extra_cost_inr']:.2f}</div></div>
    </div>
    <p class="muted" style="margin:10px 0 0 0;">
      <strong>Methodology note:</strong> Energy, CO&#8322;, and INR figures are heuristic pre-run estimates based on {metrics['assumptions']['active_power_watts']} W active draw,
      India grid factor {metrics['assumptions']['india_grid_kg_co2_per_kwh']} kg CO&#8322;/kWh, and &#8377;{metrics['assumptions']['inr_per_kwh']}/kWh tariff. For post-run hardware measurements, pair with CodeCarbon or Eco2AI.
    </p>
  </section>

  {bench_block}

  <section class="card">
    <h2>Detected Anti-Patterns ({metrics['total_findings']})</h2>
    {findings_block}
  </section>

  <footer>CodeJoule v0.1 &middot; Built by Krish Patel &middot; ABES Engineering College, Ghaziabad</footer>
</div>
</body>
</html>
"""


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="CodeJoule — Pre-run static AST energy-waste profiler for Python/ML scripts."
    )
    parser.add_argument("target", nargs="?", help="Python file or directory to scan.")
    parser.add_argument("--html", dest="html_out", help="Write standalone HTML report to this path.")
    parser.add_argument("--json", action="store_true", help="Print structured JSON output.")
    parser.add_argument("--watts", type=float, default=DEFAULT_POWER_WATTS, help="Assumed active CPU/system draw in watts.")
    parser.add_argument("--benchmark", nargs=2, metavar=("WASTEFUL_PY", "OPTIMIZED_PY"), help="Measure actual runtime & peak memory speedup between two scripts.")
    parser.add_argument("--fail-above", type=int, default=None, help="Exit with code 1 if waste score exceeds threshold (for CI/CD hooks).")
    args = parser.parse_args(argv)

    if not args.target and not args.benchmark:
        parser.error("Provide a target Python file/directory or use --benchmark.")

    findings: List[Finding] = []
    if args.target:
        files = collect_python_files(Path(args.target))
        for fpath in files:
            findings.extend(analyze_file(fpath))

    metrics = compute_metrics(findings, watts=args.watts)

    bench = None
    if args.benchmark:
        w_path, o_path = Path(args.benchmark[0]), Path(args.benchmark[1])
        bench = {
            "wasteful": run_benchmark_script(w_path),
            "optimized": run_benchmark_script(o_path),
        }

    if args.html_out:
        out_path = Path(args.html_out)
        out_path.write_text(
            generate_html_report(args.target or str(args.benchmark[0]), findings, metrics, bench),
            encoding="utf-8",
        )

    if args.json:
        payload = {"target": args.target, "metrics": metrics, "findings": [asdict(f) for f in findings]}
        if bench:
            payload["benchmark"] = bench
        print(json.dumps(payload, indent=2))
    else:
        print("=" * 68)
        print("  CodeJoule v0.1 — Pre-Run Energy & Compute-Waste Profiler")
        print("=" * 68)
        if args.target:
            print(f"Target       : {args.target}")
            print(f"Waste Score  : {metrics['waste_score']} / 100  [{metrics['grade']}]")
            c = metrics["finding_counts"]
            print(f"Findings     : {metrics['total_findings']} total  (HIGH: {c['HIGH']}, MEDIUM: {c['MEDIUM']}, LOW: {c['LOW']})")
            print(
                f"Est. Impact  : +{metrics['estimated_per_run']['extra_cpu_seconds']}s CPU/run  |  "
                f"{metrics['estimated_monthly_at_500_runs']['extra_co2_kg']:.4f} kg CO2 & "
                f"INR {metrics['estimated_monthly_at_500_runs']['extra_cost_inr']:.2f} per 500 runs"
            )
            print("-" * 68)
            for f in findings:
                print(f"[{f.severity:6}] {f.rule_id}  {Path(f.file).name}:{f.line} — {f.title}")
                print(f"         Fix: {f.suggestion}")
            if not findings:
                print("No energy-waste anti-patterns detected. Clean code!")

        if bench:
            w_ms = bench["wasteful"]["seconds"] * 1000
            o_ms = bench["optimized"]["seconds"] * 1000
            speedup = bench["wasteful"]["seconds"] / max(bench["optimized"]["seconds"], 1e-9)
            print("-" * 68)
            print(f"Benchmark    : {args.benchmark[0]}  vs  {args.benchmark[1]}")
            print(f"  Wasteful   : {w_ms:.1f} ms  |  Peak RAM: {bench['wasteful']['peak_kb']:.1f} KB")
            print(f"  Optimized  : {o_ms:.1f} ms  |  Peak RAM: {bench['optimized']['peak_kb']:.1f} KB")
            print(f"  Speedup    : {speedup:.1f}x faster")

        if args.html_out:
            print("-" * 68)
            print(f"HTML Report  : {args.html_out}")
        print("=" * 68)

    if args.fail_above is not None and metrics["waste_score"] > args.fail_above:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
