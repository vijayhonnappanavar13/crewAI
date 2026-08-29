import numpy as np
import logging

logger = logging.getLogger(__name__)

class EmbeddingService:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self._load_model()

    def _load_model(self):
        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading SentenceTransformer model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
        except Exception as e:
            logger.warning(f"SentenceTransformer model failed to load ({e}). Using fallback embedding generator.")
            self.model = None

    def generate_embedding(self, text: str) -> list[float]:
        if self.model is not None:
            embedding = self.model.encode(text, convert_to_numpy=True)
            return embedding.tolist()
        
        # Fallback deterministic pseudo-embedding (dimension 384)
        return self._deterministic_fallback_embedding(text, dimension=384)

    def generate_embeddings(self, texts: list[str]) -> list[list[float]]:
        if self.model is not None:
            embeddings = self.model.encode(texts, convert_to_numpy=True)
            return embeddings.tolist()
        
        return [self._deterministic_fallback_embedding(t, dimension=384) for t in texts]

    def _deterministic_fallback_embedding(self, text: str, dimension: int = 384) -> list[float]:
        """Creates a normalized float vector of length `dimension` based on text hash for offline testing."""
        np.random.seed(abs(hash(text)) % (2**32))
        vec = np.random.randn(dimension)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()
