from __future__ import annotations

import argparse, json
from pathlib import Path
from typing import List

from rag import retrieve

def contains_all(text: str, must: List[str]) -> bool:
    t = text.lower()
    return all(m.lower() in t for m in must)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db_dir", required=True)
    ap.add_argument("--eval_file", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--collection", type=str, default="policies")
    args = ap.parse_args()

    items = json.loads(Path(args.eval_file).read_text(encoding="utf-8"))
    total = 0
    hits = 0

    for it in items:
        q = it["question"]
        must = it.get("must_contain", [])
        ev = retrieve(args.db_dir, q, k=args.k, collection=args.collection)
        joined = "\n\n".join(c.text for c in ev)
        ok = contains_all(joined, must) if must else False
        total += 1
        hits += int(ok)

        print("="*80)
        print("Q:", q)
        print(f"HIT@{args.k}:", ok, "| must_contain:", must)
        if ev:
            top = ev[0]
            print(f"Top1: {top.source_file} p{top.page} score={top.score:.3f}")

    recall = hits / total if total else 0.0
    print("\n" + "#"*80)
    print(f"Recall@{args.k}: {recall:.3f} ({hits}/{total})")

if __name__ == "__main__":
    main()
