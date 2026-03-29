#!/usr/bin/env python3
import argparse
import ast
import json
import re
from pathlib import Path


def parse_eval_dicts(log_text: str):
    # Matches lines like:
    # [time] rollout.py:887 - eval 0: {'eval/c4': ..., 'eval/step': ...}
    # and aggregated lines from train_async.py:
    # [time] train_async.py:xx - eval 0 (aggregated): {...}
    pat = re.compile(r"\beval\s+(\d+)(?:\s+\(aggregated\))?:\s+(\{.*\})")
    parsed = []
    for line in log_text.splitlines():
        m = pat.search(line)
        if not m:
            continue
        rollout_id = int(m.group(1))
        payload = m.group(2)
        try:
            d = ast.literal_eval(payload)
            if isinstance(d, dict):
                parsed.append((rollout_id, d))
        except Exception:
            continue
    return parsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-path", type=str, required=True)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    log_path = Path(args.log_path)
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    parsed = parse_eval_dicts(text)

    if not parsed:
        raise RuntimeError(
            "No eval dict found in log. "
            "Please check whether eval ran and whether log format contains 'eval <id>: {...}'."
        )

    # Prefer the last non-empty eval dict.
    final = None
    for rollout_id, d in parsed:
        if d:
            final = {"rollout_id": rollout_id, "metrics": d}
    if final is None:
        # all eval dicts are empty
        final = {"rollout_id": parsed[-1][0], "metrics": parsed[-1][1]}

    print("[INFO] Parsed eval entries:", len(parsed))
    print("[INFO] Final eval rollout_id:", final["rollout_id"])
    print("[INFO] Final eval metrics:")
    print(json.dumps(final["metrics"], indent=2, ensure_ascii=False))

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[INFO] Saved: {out_path}")


if __name__ == "__main__":
    main()
