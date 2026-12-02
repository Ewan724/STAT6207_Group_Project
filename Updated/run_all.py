#!/usr/bin/env python3
"""Run the full baseline pipeline in order.

Usage examples:
    python3 run_all.py                 # run every stage (uses LLM cache where valid)
    python3 run_all.py --from 2        # resume from stage 02 (index as printed below)
    python3 run_all.py --force-extraction
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "group assignment"
CONFIG = APP / "config.yaml"
LOGS = APP / "logs"

STAGES = [
    ("00", "validate data / create GT and splits", "00_validate_data.py", ["--config", str(CONFIG)]),
    ("01", "local-LLM keyword extraction", "01_extract_keywords.py", ["--config", str(CONFIG)]),
    ("01b", "extraction quality vs Excel skills", "01b_extraction_quality.py", ["--config", str(CONFIG)]),
    ("02", "keyword canonicalisation and clustering", "02_merge_keywords.py", ["--config", str(CONFIG)]),
    ("03", "document matrix and autoencoder", "03_build_autoencoder.py", ["--config", str(CONFIG)]),
    ("04", "ranking and retrieval metrics", "04_rank_and_evaluate.py", ["--config", str(CONFIG)]),
    ("05", "error analysis and diagnostic figures", "05_error_analysis.py", ["--config", str(CONFIG)]),
    ("06", "report figures and comparison tables", "06_report_figures.py", ["--config", str(CONFIG)]),
    ("07", "integrity / tie-bias quality checks", "07_quality_checks.py", ["--config", str(CONFIG)]),
    ("08", "generate VALIDATION.md from artifacts", "08_make_validation.py", ["--config", str(CONFIG)]),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--from", dest="from_stage", default=None, help="stage id to start from, e.g. 02")
    p.add_argument("--to", dest="to_stage", default=None, help="stage id to stop after, e.g. 05")
    p.add_argument("--skip-extraction", action="store_true", help="reuse cached LLM extractions only")
    p.add_argument("--force-extraction", action="store_true", help="ignore LLM cache and re-extract")
    p.add_argument("--limit", type=int, default=None, help="limit extraction to first N docs (smoke test)")
    args = p.parse_args()

    ids = [s[0] for s in STAGES]
    start = ids.index(args.from_stage) if args.from_stage in ids else 0
    end = ids.index(args.to_stage) if args.to_stage in ids else len(STAGES) - 1

    LOGS.mkdir(parents=True, exist_ok=True)
    log_path = LOGS / "run_all.log"
    results = []
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n===== run_all started {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        for stage_id, label, script, base_args in STAGES[start:end + 1]:
            cmd = [sys.executable, str(APP / "scripts" / script)] + base_args
            if script == "01_extract_keywords.py":
                if args.skip_extraction:
                    print("[01] skipping extraction (reusing existing outputs)")
                    continue
                if args.force_extraction:
                    cmd.append("--force")
                if args.limit:
                    cmd.extend(["--limit", str(args.limit)])
            print(f"\n[{stage_id}] {label}")
            t0 = time.time()
            proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
            elapsed = time.time() - t0
            log.write(f"[{stage_id}] {label} ({elapsed:.1f}s) exit={proc.returncode}\n")
            if proc.stdout:
                log.write(proc.stdout + "\n")
            if proc.stderr:
                log.write("[stderr]\n" + proc.stderr + "\n")
            print(proc.stdout.strip()[-1500:])
            if proc.returncode != 0:
                print(f"stage {stage_id} FAILED (exit {proc.returncode}); see {log_path}")
                if proc.stderr:
                    print(proc.stderr.strip()[-1500:])
                sys.exit(proc.returncode)
            results.append({"stage": stage_id, "label": label, "seconds": round(elapsed, 2)})

    summary_path = LOGS / "run_all_summary.json"
    json.dump({"stages": results, "finished": time.strftime("%Y-%m-%dT%H:%M:%S")},
              open(summary_path, "w"), indent=2)
    print(f"\nAll requested stages completed. Log: {log_path}")


if __name__ == "__main__":
    main()
