import os
import logging
import numpy as np
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)

class LocalVectorStore:
    """In-memory cosine similarity vector database fallback when Pinecone API key is not set."""
    def __init__(self):
        self.vectors: Dict[str, List[float]] = {}
        self.metadatas: Dict[str, Dict[str, Any]] = {}

    def upsert(self, items: List[Dict[str, Any]]):
        for item in items:
            item_id = item["id"]
            self.vectors[item_id] = item["values"]
            self.metadatas[item_id] = item.get("metadata", {})

    def query(self, query_vector: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
        if not self.vectors:
            return []

        q_vec = np.array(query_vector)
        norm_q = np.linalg.norm(q_vec)
        if norm_q == 0:
            return []

        results = []
        for item_id, vec in self.vectors.items():
            v = np.array(vec)
            norm_v = np.linalg.norm(v)
            if norm_v == 0:
                score = 0.0
            else:
                score = float(np.dot(q_vec, v) / (norm_q * norm_v))
            
            results.append({
                "id": item_id,
                "score": score,
                "metadata": self.metadatas.get(item_id, {})
            })

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    def delete_by_source(self, filename: str):
        ids_to_del = [item_id for item_id, meta in self.metadatas.items() if meta.get("source") == filename]
        for item_id in ids_to_del:
            self.vectors.pop(item_id, None)
            self.metadatas.pop(item_id, None)

    def stats(self) -> Dict[str, Any]:
        sources = set(meta.get("source") for meta in self.metadatas.values() if "source" in meta)
        return {
            "total_vector_count": len(self.vectors),
            "documents": list(sources)
        }


class VectorStoreService:
    def __init__(self, api_key: str = "", index_name: str = "study-assistant-index", dimension: int = 384):
        self.api_key = api_key
        self.index_name = index_name
        self.dimension = dimension
        self.pinecone_client = None
        self.index = None
        self.local_store = LocalVectorStore()
        self.is_pinecone_active = False

        self._init_pinecone()

    def update_config(self, api_key: str, index_name: Optional[str] = None):
        self.api_key = api_key
        if index_name:
            self.index_name = index_name
        self._init_pinecone()

    def _init_pinecone(self):
        if not self.api_key or self.api_key.strip() == "":
            logger.info("No Pinecone API key provided. Using Local Vector Store.")
            self.is_pinecone_active = False
            return

        try:
            from pinecone import Pinecone, ServerlessSpec
            pc = Pinecone(api_key=self.api_key)
            self.pinecone_client = pc

            # Check existing indexes
            existing_indexes = [idx.name for idx in pc.list_indexes()]
            if self.index_name not in existing_indexes:
                logger.info(f"Creating Pinecone index: {self.index_name}")
                pc.create_index(
                    name=self.index_name,
                    dimension=self.dimension,
                    metric="cosine",
                    spec=ServerlessSpec(cloud="aws", region="us-east-1")
                )
            
            self.index = pc.Index(self.index_name)
            self.is_pinecone_active = True
            logger.info(f"Pinecone connected successfully to index '{self.index_name}'.")
        except Exception as e:
            logger.error(f"Pinecone initialization error: {e}. Falling back to Local Vector Store.")
            self.is_pinecone_active = False

    def upsert_chunks(self, chunks: List[Dict[str, Any]], embeddings: List[List[float]]):
        """
        Upserts chunks and their corresponding dense embeddings into Pinecone (or local fallback).
        """
        vectors_to_upsert = []
        for chunk, emb in zip(chunks, embeddings):
            vectors_to_upsert.append({
                "id": chunk["id"],
                "values": emb,
                "metadata": chunk["metadata"]
            })

        # Always upsert to local store so fallback search works instantly
        self.local_store.upsert(vectors_to_upsert)

        if self.is_pinecone_active and self.index:
            try:
                # Upsert in batches of 100
                batch_size = 100
                for i in range(0, len(vectors_to_upsert), batch_size):
                    batch = vectors_to_upsert[i:i + batch_size]
                    self.index.upsert(vectors=batch)
                logger.info(f"Upserted {len(vectors_to_upsert)} vectors to Pinecone index '{self.index_name}'.")
            except Exception as e:
                logger.error(f"Error upserting vectors to Pinecone: {e}")

    def query(self, query_embedding: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieves top_k relevant text chunks matching query embedding.
        """
        if self.is_pinecone_active and self.index:
            try:
                response = self.index.query(
                    vector=query_embedding,
                    top_k=top_k,
                    include_metadata=True
                )
                results = []
                for match in response.get("matches", []):
                    results.append({
                        "id": match["id"],
                        "score": float(match.get("score", 0.0)),
                        "metadata": match.get("metadata", {})
                    })
                return results
            except Exception as e:
                logger.error(f"Pinecone query error ({e}). Falling back to local vector search.")

        # Fallback to local vector search
        return self.local_store.query(query_embedding, top_k=top_k)

    def get_stats(self) -> Dict[str, Any]:
        mode = "Pinecone Cloud" if self.is_pinecone_active else "Local Memory Mode"
        stats = self.local_store.stats()
        stats["vector_store_mode"] = mode
        stats["index_name"] = self.index_name
        return stats
