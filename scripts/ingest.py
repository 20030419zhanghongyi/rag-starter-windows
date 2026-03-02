from pathlib import Path
import argparse

import yaml

from core.rag_engine import LexingRAGEngine

ROOT = Path(__file__).resolve().parents[1]


def load_policy() -> dict:
    cfg = ROOT / "configs" / "policy.yaml"
    return yaml.safe_load(cfg.read_text(encoding="utf-8"))


def choose_docs_dir(arg_docs: str = None) -> Path:
    if arg_docs:
        return (ROOT / arg_docs).resolve() if not Path(arg_docs).is_absolute() else Path(arg_docs)

    data_docs = ROOT / "data" / "documents"
    sample_docs = ROOT / "samples" / "documents"
    return sample_docs if sample_docs.exists() else data_docs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or update vector index from markdown files")
    parser.add_argument("--docs", default=None, help="Documents directory, default: samples/documents")
    parser.add_argument("--no-reset", action="store_true", help="Do not reset existing vector DB")
    args = parser.parse_args()

    policy = load_policy()
    docs_dir = choose_docs_dir(args.docs)
    if not docs_dir.exists():
        raise RuntimeError(f"documents dir not found: {docs_dir}")

    rag = LexingRAGEngine(policy=policy)
    stats = rag.build_or_update_index(str(docs_dir), reset=not args.no_reset)

    print("Ingest done.")
    print(f"docs_dir: {docs_dir}")
    print(f"docs: {stats.get('docs', 0)}")
    print(f"chunks: {stats.get('chunks', 0)}")
    print(f"persist_dir: {policy.get('persist_dir')}")


if __name__ == "__main__":
    main()
