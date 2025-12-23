# loaders/loader.py - UPDATED: Added source_type to metadata
"""
Universal PDF loader with multi-level chunking.
Works with any PDF type - no hardcoded patterns.
Optimized for memory efficiency on 8GB RAM systems.
"""

import os
import re
from typing import List, Dict, Any, Tuple
import fitz  # PyMuPDF

# Pre-compiled regex patterns for performance
PATTERN_HYPHENATION = re.compile(r"(\w)-\n(\w)")
PATTERN_WHITESPACE = re.compile(r"\s+")
PATTERN_SENTENCE_BOUNDARY = re.compile(r'[.!?]\s+')

# Chunk configuration (configurable, not hardcoded)
CHUNK_CONFIG = {
    'small': {'size': 500, 'overlap': 50},
    'medium': {'size': 1000, 'overlap': 100},
    'large': {'size': 2000, 'overlap': 200}
}

# Sentence boundary search window (characters to look back)
SENTENCE_SEARCH_WINDOW = 300


def clean_text(text: str) -> str:
    """
    Remove hyphenation and clean whitespace.
    
    Args:
        text: Raw text from PDF
    
    Returns:
        Cleaned text
    """
    if not text:
        return ""
    
    # Fix word breaks caused by hyphenation
    text = PATTERN_HYPHENATION.sub(r"\1\2", text)
    
    # Normalize whitespace
    text = PATTERN_WHITESPACE.sub(" ", text)
    
    return text.strip()


def create_chunks(
    text: str, 
    size: int, 
    overlap: int,
    search_window: int = SENTENCE_SEARCH_WINDOW
) -> List[str]:
    """
    Create overlapping chunks with sentence boundary awareness.
    
    Args:
        text: Text to chunk
        size: Target chunk size in characters
        overlap: Overlap between chunks in characters
        search_window: Characters to search back for sentence boundary
    
    Returns:
        List of text chunks
    """
    if not text or len(text) <= size:
        return [text] if text.strip() else []
    
    chunks = []
    start = 0
    text_len = len(text)
    
    while start < text_len:
        end = start + size
        
        # Try to break at sentence boundary if not at the end
        if end < text_len:
            search_start = max(start, end - search_window)
            search_text = text[search_start:end]
            
            # Find all sentence boundaries
            matches = list(PATTERN_SENTENCE_BOUNDARY.finditer(search_text))
            
            # Use the last match if found
            if matches:
                last_match = matches[-1]
                end = search_start + last_match.end()
        
        # Extract and add chunk
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        
        # Move start position with overlap
        start = end - overlap if end < text_len else text_len
    
    return chunks


def chunk_text_multi_level(
    text: str,
    config: Dict[str, Dict[str, int]] = None
) -> Dict[str, List[str]]:
    """
    Create multiple chunk sizes for better retrieval.
    
    Args:
        text: Text to chunk
        config: Optional custom chunk configuration
    
    Returns:
        Dictionary with chunk size names as keys and chunk lists as values
    """
    if config is None:
        config = CHUNK_CONFIG
    
    if not text:
        return {size_name: [] for size_name in config.keys()}
    
    result = {}
    
    for size_name, params in config.items():
        result[size_name] = create_chunks(
            text, 
            params['size'], 
            params['overlap']
        )
    
    return result


def load_pdf_records(
    pdf_path: str,
    chunk_config: Dict[str, Dict[str, int]] = None
) -> List[Dict[str, Any]]:
    """
    Universal PDF loader - works with ANY PDF.
    No hardcoded patterns or metadata.
    Creates multi-level chunks for optimal retrieval.
    
    Args:
        pdf_path: Path to PDF file
        chunk_config: Optional custom chunk configuration
    
    Returns:
        List of records with text and metadata
    """
    # Validation
    if not os.path.isfile(pdf_path):
        print(f"❌ PDF not found: {pdf_path}")
        return []
    
    # Use default config if not provided
    if chunk_config is None:
        chunk_config = CHUNK_CONFIG
    
    # Open PDF
    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        print(f"❌ Error opening PDF: {e}")
        return []
    
    filename = os.path.basename(pdf_path)
    page_count = len(doc)
    
    print(f"📄 Processing: {filename} ({page_count} pages)")
    
    records = []
    
    # Process each page
    for page_num in range(page_count):
        try:
            page = doc.load_page(page_num)
            page_text = page.get_text("text")
            
            # Clean text
            page_text = clean_text(page_text)
            
            # Skip empty pages
            if not page_text.strip():
                continue
            
            # Create multi-level chunks
            chunked = chunk_text_multi_level(page_text, chunk_config)
            
            # Add all chunk sizes to records
            for size_name, chunks in chunked.items():
                for chunk_idx, chunk in enumerate(chunks):
                    metadata = {
                        "source": filename,
                        "source_type": "pdf",  # ✅ ADDED: source_type for consistency
                        "chunk_size": size_name,
                        "page": page_num + 1,
                        "chunk_index": chunk_idx,
                        "char_count": len(chunk)
                    }
                    
                    records.append({
                        "text": chunk, 
                        "metadata": metadata
                    })
        
        except Exception as e:
            print(f"⚠️  Error processing page {page_num + 1}: {e}")
            continue
    
    # Close document
    doc.close()
    
    # Generate summary
    if records:
        summary = {}
        for size_name in chunk_config.keys():
            count = sum(1 for r in records if r['metadata']['chunk_size'] == size_name)
            summary[size_name] = count
        
        print(f"✅ Created {len(records)} chunks:")
        for size_name, count in summary.items():
            size_chars = chunk_config[size_name]['size']
            print(f"   📌 {size_name.capitalize()} ({size_chars} chars): {count}")
    else:
        print("⚠️  No chunks created from PDF")
    
    return records


def load_multiple_pdfs(
    pdf_paths: List[str],
    chunk_config: Dict[str, Dict[str, int]] = None
) -> List[Dict[str, Any]]:
    """
    Load multiple PDFs efficiently.
    
    Args:
        pdf_paths: List of PDF file paths
        chunk_config: Optional custom chunk configuration
    
    Returns:
        Combined list of records from all PDFs
    """
    all_records = []
    
    for pdf_path in pdf_paths:
        records = load_pdf_records(pdf_path, chunk_config)
        all_records.extend(records)
    
    if all_records:
        print(f"\n✅ Total records from {len(pdf_paths)} PDFs: {len(all_records)}")
    
    return all_records


def get_loader_stats(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Get statistics about loaded records.
    
    Args:
        records: List of loaded records
    
    Returns:
        Dictionary with statistics
    """
    if not records:
        return {
            'total_records': 0,
            'total_chars': 0,
            'avg_chunk_size': 0,
            'sources': [],
            'chunks_by_size': {}
        }
    
    total_chars = sum(r['metadata']['char_count'] for r in records)
    sources = list(set(r['metadata']['source'] for r in records))
    
    chunks_by_size = {}
    for r in records:
        size = r['metadata']['chunk_size']
        chunks_by_size[size] = chunks_by_size.get(size, 0) + 1
    
    return {
        'total_records': len(records),
        'total_chars': total_chars,
        'avg_chunk_size': total_chars // len(records),
        'sources': sources,
        'chunks_by_size': chunks_by_size
    }