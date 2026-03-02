import hashlib
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from core.simple_embeddings import SimpleHashEmbeddings


class LexingRAGEngine:
    """Minimal RAG engine used by ingest/query scripts and API."""

    def __init__(
        self,
        policy: Optional[dict] = None,
        db_path: str = "./data/vector_db",
        docs_path: str = "./data/documents",
    ) -> None:
        self.policy = policy or {}
        self.db_path = self.policy.get("persist_dir", db_path)
        self.docs_path = self.policy.get("docs_path", docs_path)
        self.collection_name = self.policy.get("collection_name", "lexing_docs")
        self.chunk_size = int(self.policy.get("chunk_size", 500))
        self.chunk_overlap = int(self.policy.get("chunk_overlap", 50))
        self.top_k = int(self.policy.get("top_k", 3))
        self.score_threshold = float(self.policy.get("score_threshold", 0.0))

        embed_dim = int(self.policy.get("embedding_dim", 384))
        self.embeddings = SimpleHashEmbeddings(dim=embed_dim)

        os.makedirs(self.db_path, exist_ok=True)
        self.vector_db = Chroma(
            collection_name=self.collection_name,
            persist_directory=self.db_path,
            embedding_function=self.embeddings,
        )

    def _stable_doc_id(self, source_path: str) -> str:
        p = Path(source_path)
        try:
            rel = p.relative_to(Path(self.docs_path))
            key = str(rel).replace("\\", "/")
        except Exception:
            key = p.name
        return hashlib.md5(key.encode("utf-8")).hexdigest()[:12]

    def _ensure_docs_dir(self, docs_dir: str) -> None:
        os.makedirs(docs_dir, exist_ok=True)

    def build_or_update_index(self, documents_dir: str, reset: bool = True) -> Dict[str, int]:
        self.docs_path = documents_dir
        self._ensure_docs_dir(documents_dir)

        if reset:
            if os.path.exists(self.db_path):
                shutil.rmtree(self.db_path, ignore_errors=True)
            os.makedirs(self.db_path, exist_ok=True)
            self.vector_db = Chroma(
                collection_name=self.collection_name,
                persist_directory=self.db_path,
                embedding_function=self.embeddings,
            )

        loader = DirectoryLoader(
            documents_dir,
            glob="**/*.md",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
            show_progress=True,
        )
        documents = loader.load()
        if not documents:
            return {"docs": 0, "chunks": 0}

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        split_docs = splitter.split_documents(documents)

        by_doc_counter: Dict[str, int] = {}
        for d in split_docs:
            src = d.metadata.get("source", "unknown")
            doc_id = self._stable_doc_id(src)
            idx = by_doc_counter.get(doc_id, 0)
            by_doc_counter[doc_id] = idx + 1

            d.metadata["doc_id"] = doc_id
            d.metadata["chunk_id"] = idx
            d.metadata["source"] = Path(src).name if src != "unknown" else "unknown"
            d.metadata["title"] = Path(src).stem if src != "unknown" else "unknown"

        self.vector_db.add_documents(split_docs)
        try:
            self.vector_db.persist()
        except Exception:
            pass

        return {"docs": len(documents), "chunks": len(split_docs)}

    def update_knowledge(self) -> bool:
        self.build_or_update_index(self.docs_path, reset=True)
        return True

    def query(self, question: str, k: Optional[int] = None) -> List[Dict[str, Any]]:
        top_k = int(k or self.top_k)
        hits: List[Dict[str, Any]] = []

        try:
            results = self.vector_db.similarity_search_with_score(question, k=top_k)
            for doc, score in results:
                # Chroma score is distance; lower is better. Convert to a simple bounded similarity.
                similarity = 1.0 / (1.0 + float(score))
                hits.append(
                    {
                        "text": doc.page_content,
                        "score": similarity,
                        "doc_id": doc.metadata.get("doc_id"),
                        "chunk_id": doc.metadata.get("chunk_id"),
                        "source": doc.metadata.get("source"),
                        "title": doc.metadata.get("title"),
                    }
                )
        except Exception:
            docs = self.vector_db.similarity_search(question, k=top_k)
            for doc in docs:
                hits.append(
                    {
                        "text": doc.page_content,
                        "score": 1.0,
                        "doc_id": doc.metadata.get("doc_id"),
                        "chunk_id": doc.metadata.get("chunk_id"),
                        "source": doc.metadata.get("source"),
                        "title": doc.metadata.get("title"),
                    }
                )

        if self.score_threshold > 0:
            hits = [h for h in hits if h.get("score", 0.0) >= self.score_threshold]
        return hits

    def query_context(self, question: str, k: Optional[int] = None) -> str:
        hits = self.query(question, k=k)
        if not hits:
            return "No relevant context found in vector store."
        return "\n---\n".join([h["text"] for h in hits])
