"""Sparse index implementation using BM25 with Chinese tokenization support."""

import json
import os
import pickle
from pathlib import Path
from typing import List, Tuple, Optional

import jieba
from rank_bm25 import BM25Okapi
import numpy as np

from models import DocumentChunk


class SparseIndex:
    """BM25-based sparse index for document retrieval with Chinese support."""

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25,
        persist_dir: Optional[str] = None,
    ):
        """
        Initialize SparseIndex with BM25 parameters.

        Args:
            k1: BM25 parameter k1, controls term frequency saturation.
            b: BM25 parameter b, controls document length normalization.
            epsilon: BM25 parameter epsilon, for idf smoothing.
            persist_dir: Optional directory path for persisting index to disk.
                If provided, index will be loaded from disk on init if available,
                and saved after build_index().
        """
        self.k1 = k1
        self.b = b
        self.epsilon = epsilon
        self.bm25: Optional[BM25Okapi] = None
        self.tokenized_docs: List[List[str]] = []
        self.chunks: List[DocumentChunk] = []
        self._is_built = False
        self.persist_dir = Path(persist_dir) if persist_dir else None

        if self.persist_dir:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._load_from_disk()

    def _tokenize_chinese(self, text: str) -> List[str]:
        """Tokenize Chinese text using jieba."""
        return list(jieba.cut(text))

    def _persist_path(self, suffix: str) -> Path:
        """Get path for a persistence file."""
        if not self.persist_dir:
            raise ValueError("persist_dir not configured")
        return self.persist_dir / f"sparse_index_{suffix}"

    def _save_to_disk(self) -> None:
        """Save index data to disk."""
        if not self.persist_dir:
            return

        # Save tokenized docs
        token_path = self._persist_path("tokens.pkl")
        with open(token_path, "wb") as f:
            pickle.dump(self.tokenized_docs, f)

        # Save chunk metadata (text + metadata dicts)
        chunk_data = [
            {
                "text": c.text,
                "metadata": c.metadata.model_dump(),
            }
            for c in self.chunks
        ]
        chunk_path = self._persist_path("chunks.json")
        with open(chunk_path, "w", encoding="utf-8") as f:
            json.dump(chunk_data, f, ensure_ascii=False)

    def _load_from_disk(self) -> bool:
        """Load index data from disk if available.

        Returns:
            True if index was loaded successfully, False otherwise.
        """
        if not self.persist_dir:
            return False

        token_path = self._persist_path("tokens.pkl")
        chunk_path = self._persist_path("chunks.json")

        if not token_path.exists() or not chunk_path.exists():
            return False

        try:
            with open(token_path, "rb") as f:
                self.tokenized_docs = pickle.load(f)

            with open(chunk_path, "r", encoding="utf-8") as f:
                chunk_data = json.load(f)

            from models import ChunkMetadata

            self.chunks = [
                DocumentChunk(
                    text=item["text"],
                    metadata=ChunkMetadata(**item["metadata"]),
                )
                for item in chunk_data
            ]

            if self.tokenized_docs:
                self.bm25 = BM25Okapi(
                    self.tokenized_docs,
                    k1=self.k1,
                    b=self.b,
                    epsilon=self.epsilon,
                )
                self._is_built = True

            return self._is_built

        except Exception:
            self.tokenized_docs = []
            self.chunks = []
            self.bm25 = None
            self._is_built = False
            return False

    def build_index(self, chunks: List[DocumentChunk]) -> None:
        """Build BM25 index from document chunks."""
        if not chunks:
            raise ValueError("Cannot build index from empty chunks list")

        self.chunks = chunks

        self.tokenized_docs = [
            self._tokenize_chinese(chunk.text) for chunk in chunks
        ]

        self.bm25 = BM25Okapi(
            self.tokenized_docs,
            k1=self.k1,
            b=self.b,
            epsilon=self.epsilon,
        )

        self._is_built = True
        self._save_to_disk()

    def search(
        self, query: str, top_k: int = 10
    ) -> List[Tuple[DocumentChunk, float]]:
        """Search for relevant chunks using BM25 scoring."""
        if not self._is_built:
            raise ValueError(
                "Index has not been built. Please call build_index() first."
            )

        if top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        tokenized_query = self._tokenize_chinese(query)
        scores = self.bm25.get_scores(tokenized_query)

        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            score = float(scores[idx])
            if score > 0:
                results.append((self.chunks[idx], score))

        return results

    def get_index_stats(self) -> dict:
        """Get statistics about the current index."""
        if not self._is_built:
            return {
                "is_built": False,
                "num_documents": 0,
                "total_tokens": 0,
                "avg_doc_length": 0.0,
                "persist_dir": str(self.persist_dir) if self.persist_dir else None,
            }

        total_tokens = sum(len(doc) for doc in self.tokenized_docs)
        avg_doc_length = (
            total_tokens / len(self.tokenized_docs) if self.tokenized_docs else 0
        )

        return {
            "is_built": True,
            "num_documents": len(self.chunks),
            "total_tokens": total_tokens,
            "avg_doc_length": avg_doc_length,
            "persist_dir": str(self.persist_dir) if self.persist_dir else None,
        }
