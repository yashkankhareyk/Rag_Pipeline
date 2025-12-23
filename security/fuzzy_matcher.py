# security/fuzzy_matcher.py
"""
Dynamic fuzzy matching using rapidfuzz.
No hardcoded vocabulary - extracts domain terms from context.
"""

from typing import List, Tuple, Dict, Any, Optional, Set
import re
from rapidfuzz import fuzz, process

# Pre-compiled regex patterns for performance
PATTERN_WORDS = re.compile(r'\b[a-z]{4,}\b')
PATTERN_WORD_BOUNDARY = re.compile(r'\b\w+\b')

# Common stop words as frozenset for O(1) lookup
COMMON_WORDS = frozenset({
    'that', 'this', 'with', 'from', 'have', 'will', 'your', 'they',
    'been', 'their', 'which', 'about', 'would', 'there', 'could',
    'other', 'than', 'then', 'them', 'these', 'those', 'when',
    'where', 'while', 'after', 'before', 'between', 'during',
    'through', 'into', 'over', 'under', 'again', 'further',
    'once', 'here', 'more', 'most', 'such', 'only', 'same',
    'also', 'just', 'should', 'being', 'having', 'doing',
    'some', 'many', 'much', 'very', 'well', 'even', 'back',
    'still', 'like', 'make', 'made', 'take', 'come',
    'give', 'know', 'think', 'see', 'get', 'use', 'find',
    'tell', 'ask', 'work', 'seem', 'feel', 'try', 'leave',
    'call', 'keep', 'need', 'become', 'want', 'show', 'help'
})

def extract_domain_terms(text: str, min_length: int = 4) -> Set[str]:
    """
    Extract potential domain-specific terms from text.
    Returns unique words that could be technical terms.
    
    Args:
        text: Source text to extract terms from
        min_length: Minimum word length to consider
    
    Returns:
        Set of domain-specific terms
    """
    if not text:
        return set()
    
    # Extract words efficiently with single regex call
    text_lower = text.lower()
    words = PATTERN_WORDS.findall(text_lower)
    
    # Filter common words using frozenset for O(1) lookup
    domain_terms = {w for w in words if w not in COMMON_WORDS}
    
    return domain_terms

def fuzzy_correct_query(
    query: str, 
    context_vocabulary: Optional[Set[str]] = None, 
    threshold: int = 80
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Correct typos using rapidfuzz.
    
    Args:
        query: User input query
        context_vocabulary: Set of domain-specific terms (optional)
        threshold: Minimum similarity score (0-100) for correction
    
    Returns:
        Tuple of (corrected_query, list_of_corrections)
    """
    corrections = []
    
    # Early exit if no vocabulary
    if not context_vocabulary:
        return query, corrections
    
    # Extract words once
    words = PATTERN_WORD_BOUNDARY.findall(query)
    
    if not words:
        return query, corrections
    
    corrected_query = query
    
    for word in words:
        # Skip short words, numbers, or already processed
        if len(word) <= 3 or word.isdigit():
            continue
        
        word_lower = word.lower()
        
        # Skip if already correct
        if word_lower in context_vocabulary:
            continue
        
        # Find best match using rapidfuzz
        match = process.extractOne(
            word_lower,
            context_vocabulary,
            scorer=fuzz.ratio,
            score_cutoff=threshold
        )
        
        if match:
            matched_word, score, _ = match
            
            # Only correct if different and above threshold
            if score >= threshold and word_lower != matched_word:
                corrections.append({
                    "original": word,
                    "corrected": matched_word,
                    "confidence": score
                })
                
                # Replace in query with word boundary matching
                pattern = re.compile(r'\b' + re.escape(word) + r'\b', re.IGNORECASE)
                corrected_query = pattern.sub(matched_word, corrected_query, count=1)
    
    return corrected_query, corrections

def enhance_query(
    query: str, 
    knowledge_base_text: Optional[str] = None,
    threshold: int = 80,
    min_term_length: int = 4
) -> Dict[str, Any]:
    """
    Enhance query with dynamic fuzzy correction.
    
    Args:
        query: User input query
        knowledge_base_text: Sample text from knowledge base to extract vocabulary
        threshold: Minimum similarity score for corrections
        min_term_length: Minimum length for domain terms
    
    Returns:
        dict with correction metadata
    """
    # Early exit if no query
    if not query:
        return {
            'original': query,
            'corrected': query,
            'corrections': [],
            'confidence': 100.0,
            'vocabulary_size': 0
        }
    
    # Extract vocabulary from knowledge base if provided
    vocabulary = set()
    if knowledge_base_text:
        vocabulary = extract_domain_terms(knowledge_base_text, min_length=min_term_length)
    
    # Perform fuzzy correction
    corrected, corrections = fuzzy_correct_query(query, vocabulary, threshold=threshold)
    
    # Calculate average confidence
    avg_confidence = 100.0
    if corrections:
        avg_confidence = sum(c['confidence'] for c in corrections) / len(corrections)
    
    return {
        'original': query,
        'corrected': corrected,
        'corrections': corrections,
        'confidence': avg_confidence,
        'vocabulary_size': len(vocabulary)
    }

# ========== Optional: Batch Processing for Multiple Queries ==========
def batch_enhance_queries(
    queries: List[str],
    knowledge_base_text: Optional[str] = None,
    threshold: int = 80
) -> List[Dict[str, Any]]:
    """
    Enhance multiple queries efficiently by extracting vocabulary once.
    
    Args:
        queries: List of queries to enhance
        knowledge_base_text: Sample text from knowledge base
        threshold: Minimum similarity score
    
    Returns:
        List of enhancement results
    """
    if not queries:
        return []
    
    # Extract vocabulary once for all queries
    vocabulary = set()
    if knowledge_base_text:
        vocabulary = extract_domain_terms(knowledge_base_text)
    
    # Process all queries with shared vocabulary
    results = []
    for query in queries:
        corrected, corrections = fuzzy_correct_query(query, vocabulary, threshold)
        
        avg_confidence = 100.0
        if corrections:
            avg_confidence = sum(c['confidence'] for c in corrections) / len(corrections)
        
        results.append({
            'original': query,
            'corrected': corrected,
            'corrections': corrections,
            'confidence': avg_confidence,
            'vocabulary_size': len(vocabulary)
        })
    
    return results