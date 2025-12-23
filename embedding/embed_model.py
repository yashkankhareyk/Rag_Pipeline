# embedding/embed_model.py
"""
Lightweight embedding model for 8GB RAM, no GPU
Optimized for CPU-only inference
"""

from sentence_transformers import SentenceTransformer
import warnings

# Suppress warnings
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning, module='transformers')

_MODEL = None

def get_embedding_model():
    """
    Lightweight embedding model for 8GB RAM, no GPU.
    Uses all-MiniLM-L6-v2: ~120MB, fast CPU inference, 384 dimensions.
    """
    global _MODEL
    
    if _MODEL is None:
        # Use smallest efficient model for CPU
        _MODEL = SentenceTransformer(
            'all-MiniLM-L6-v2', 
            device='cpu',
            cache_folder='./.model_cache'  # Local cache to avoid re-downloads
        )
        
        # Optimize for CPU inference
        _MODEL.max_seq_length = 256  # Reduce from default 512 for speed
        
        print(f"✅ Embedding model loaded: all-MiniLM-L6-v2 (CPU)")
        print(f"   Dimensions: {_MODEL.get_sentence_embedding_dimension()}")
        print(f"   Max sequence length: {_MODEL.max_seq_length}")
    
    return _MODEL


def encode_batch(texts: list, batch_size: int = 32, show_progress: bool = False):
    """
    Batch encode texts efficiently.
    
    Args:
        texts: List of texts to encode
        batch_size: Batch size for encoding (lower = less RAM)
        show_progress: Show progress bar
    
    Returns:
        Numpy array of embeddings
    """
    model = get_embedding_model()
    
    return model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
        normalize_embeddings=True  # Normalized for cosine similarity
    )


def get_model_info():
    """Get embedding model information"""
    model = get_embedding_model()
    
    return {
        'model_name': 'all-MiniLM-L6-v2',
        'dimensions': model.get_sentence_embedding_dimension(),
        'max_seq_length': model.max_seq_length,
        'device': 'cpu',
        'normalized': True
    } 