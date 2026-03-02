from pathlib import Path
import argparse
import sys

import yaml

from core.rag_engine import LexingRAGEngine

ROOT = Path(__file__).resolve().parents[1]


def load_policy() -> dict:
    cfg = ROOT / "configs" / "policy.yaml"
    return yaml.safe_load(cfg.read_text(encoding="utf-8"))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Query top-k context chunks from vector DB")
    parser.add_argument("question", nargs="?", default="What is this repository for?")
    parser.add_argument("--k", type=int, default=None, help="Override top_k from policy")
    args = parser.parse_args()

    policy = load_policy()
    rag = LexingRAGEngine(policy=policy)
    hits = rag.query(args.question, k=args.k)

    print(f"question: {args.question}")
    print(f"hits: {len(hits)}")
    for i, hit in enumerate(hits, start=1):
        score = hit.get("score", 0.0)
        source = hit.get("source", "unknown")
        text = hit.get("text", "").strip().replace("\ufeff", "").replace("\n", " ")
        print(f"[{i}] score={score:.4f} source={source}")
        print(text[:280])
        print("-")


if __name__ == "__main__":
    main()
