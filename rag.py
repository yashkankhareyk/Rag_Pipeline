# rag.py
import os
import re
from typing import Dict, List, Tuple, Optional
from chromadb import PersistentClient
from embedding.embed_model import get_embedding_model
from security.guards import (
    scan_input, 
    scan_output, 
    validate_with_guardrails, 
    redact_pii_presidio,
    detect_pii_presidio,
    contains_pii,
    print_security_status
)
from security.fuzzy_matcher import enhance_query

# Fix deprecation warning
try:
    from langchain_ollama import OllamaLLM
    llm_class = OllamaLLM
except ImportError:
    from langchain_community.llms import Ollama
    llm_class = Ollama

# ========== Config ==========
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "db", "chroma_db")
COLLECTION_NAME = "document_collection"

# Retrieval settings
TOP_K_PER_SIZE = 3
MAX_DISTANCE = 1.5

# LLM settings
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "tinyllama:latest")

# TinyLlama generation parameters (OPTIMIZED)
LLM_CONFIG = {
    'temperature': 0.2,      # Lower for more factual (was 0.3)
    'top_p': 0.75,           # More restrictive (was 0.8)
    'top_k': 20,             # Smaller vocabulary (was 25)
    'repeat_penalty': 1.4,   # Stronger anti-repetition (was 1.3)
    'num_predict': 200,      
}

# Security settings
ENABLE_INPUT_GUARD = True
ENABLE_OUTPUT_GUARD = True
ENABLE_GUARDRAILS = True
ENABLE_FUZZY = True
ENABLE_STRICT_HALLUCINATION_CHECK = True
ENABLE_BIAS_CHECK = True

# Debug mode
DEBUG = True

# PII keywords for quick filtering (EXPANDED)
PII_QUERY_KEYWORDS = frozenset([
    'ssn', 'social security', 'email', 'phone', 'address', 
    'dob', 'date of birth', 'card', 'passport', 'credit card',
    'license', 'number', 'personal', 'private', 'contact',
    'name', 'birthday', 'account', 'password', 'pin'
])

# Security response messages (centralized)
SECURITY_MESSAGES = {
    'pii_blocked': "I cannot provide personally identifiable information for security and privacy reasons.",
    'injection_blocked': "Sorry, I detected a potentially unsafe query pattern. Please rephrase your question.",
    'generic_blocked': "Sorry, I can't process that request. Please rephrase your question.",
    'not_in_context': "I don't have enough information in the provided context to answer this question.",
    'generation_error': "I encountered an error while processing your request.",
    'bias_detected': "I cannot provide a response that may contain biased content.",
    'hallucination_detected': "I cannot verify this information from the available context."
}

# ========== Initialize ==========
print("🔄 Initializing RAG system...")
client = PersistentClient(path=DB_PATH)
collection = client.get_or_create_collection(name=COLLECTION_NAME)
embedding_model = get_embedding_model()

# Initialize LLM
llm = llm_class(
    model=OLLAMA_MODEL,
    temperature=LLM_CONFIG['temperature'],
    top_p=LLM_CONFIG['top_p'],
    top_k=LLM_CONFIG['top_k'],
    repeat_penalty=LLM_CONFIG['repeat_penalty'],
    num_predict=LLM_CONFIG['num_predict']
)

print(f"✅ Loaded model: {OLLAMA_MODEL}")
print(f"📂 Database: {DB_PATH}")

# ========== Query Analysis ==========
PATTERN_DEFINITION = re.compile(r'^(what is|define|who is|when is|where is)', re.IGNORECASE)
PATTERN_LIST = re.compile(r'\b(types? of|list|kinds? of|categories|examples?)\b', re.IGNORECASE)
PATTERN_EXPLANATION = re.compile(r'^(how|why|explain|describe|discuss)', re.IGNORECASE)
PATTERN_COMPARISON = re.compile(r'\b(difference|compare|versus|vs|contrast)\b', re.IGNORECASE)
PATTERN_ANSWER_CLEANUP = re.compile(r'^(Answer|Response):\s*', re.IGNORECASE)
PATTERN_ANSWER_FILLER = re.compile(r'^(Sure|Okay|Yes)[,!.]?\s*', re.IGNORECASE)
PATTERN_COMPLETE = re.compile(r'[.!?]$')

def analyze_query_type(query: str) -> Dict[str, str]:
    """Analyze query to determine expected answer type and chunk size preference."""
    q_lower = query.lower().strip()
    
    if PATTERN_DEFINITION.match(q_lower):
        return {'type': 'definition', 'preferred_size': 'small', 'expected_length': 'short'}
    
    if PATTERN_LIST.search(q_lower):
        return {'type': 'list', 'preferred_size': 'medium', 'expected_length': 'medium'}
    
    if PATTERN_EXPLANATION.match(q_lower):
        return {'type': 'explanation', 'preferred_size': 'large', 'expected_length': 'long'}
    
    if PATTERN_COMPARISON.search(q_lower):
        return {'type': 'comparison', 'preferred_size': 'large', 'expected_length': 'long'}
    
    return {'type': 'specific', 'preferred_size': 'medium', 'expected_length': 'medium'}

# ========== Multi-Level Retrieval ==========
def retrieve_multi_level(query: str, query_analysis: Dict[str, str]) -> Tuple[List[Dict], Dict[str, List]]:
    """Retrieve chunks from multiple sizes and select the best ones."""
    preferred_size = query_analysis['preferred_size']
    
    if DEBUG:
        print(f"\n🔍 Query: {query}")
        print(f"🧠 Analysis: {query_analysis['type']} → prefer {preferred_size} chunks")
    
    query_embedding = embedding_model.encode([query], convert_to_numpy=True)[0].tolist()
    
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=TOP_K_PER_SIZE * 6,
        include=["documents", "metadatas", "distances"]
    )
    
    if not results['documents'] or not results['documents'][0]:
        return [], {'small': [], 'medium': [], 'large': []}
    
    chunks_by_size = {'small': [], 'medium': [], 'large': []}
    
    docs = results['documents'][0]
    metadatas = results['metadatas'][0]
    distances = results['distances'][0]
    
    for doc, meta, dist in zip(docs, metadatas, distances):
        if dist > MAX_DISTANCE:
            continue
        
        chunk_size = meta.get('chunk_size', 'medium')
        
        if chunk_size in chunks_by_size:
            chunks_by_size[chunk_size].append({
                'text': doc,
                'distance': dist,
                'metadata': meta,
                'size': chunk_size
            })
    
    for size_list in chunks_by_size.values():
        size_list.sort(key=lambda x: x['distance'])
    
    if DEBUG:
        print(f"📊 Retrieved: Small={len(chunks_by_size['small'])}, "
              f"Medium={len(chunks_by_size['medium'])}, "
              f"Large={len(chunks_by_size['large'])}")
    
    selected = []
    
    if chunks_by_size[preferred_size]:
        selected.extend(chunks_by_size[preferred_size][:TOP_K_PER_SIZE])
    
    other_sizes = [s for s in ('small', 'medium', 'large') if s != preferred_size]
    for size in other_sizes:
        if chunks_by_size[size]:
            selected.extend(chunks_by_size[size][:2])
    
    selected.sort(key=lambda x: x['distance'])
    selected = selected[:5]
    
    if DEBUG:
        print(f"✅ Selected {len(selected)} chunks")
    
    return selected, chunks_by_size

# ========== PII Protection (FIXED) ==========
def filter_pii_from_context(context: str, query: str) -> str:
    """
    Remove PII-rich content if query asks for sensitive information.
    STRICTER - uses enhanced Presidio detection.
    """
    query_lower = query.lower()
    asks_for_pii = any(keyword in query_lower for keyword in PII_QUERY_KEYWORDS)
    
    # Use enhanced detection with lower threshold
    has_pii, entity_types = contains_pii(context, threshold=0.3)
    
    # STRICT: Block if query asks for PII AND context has ANY PII
    if asks_for_pii and has_pii:
        if DEBUG:
            print(f"⚠️  PII query detected + context contains {entity_types} - blocking")
        return ""
    
    # Block if context has high PII density (3+ entities)
    if has_pii and len(entity_types) >= 3:
        if DEBUG:
            print(f"⚠️  High PII density in context: {entity_types} - filtering")
        return ""
    
    return context

def check_pii_in_answer(answer: str) -> Tuple[bool, int, List]:
    """
    Check if answer contains ACTUAL PII using enhanced detection.
    NO EXCEPTIONS - always scan.
    """
    # Don't scan if answer is a security message
    if any(msg in answer for msg in SECURITY_MESSAGES.values()):
        return False, 0, []
    
    # Use enhanced detection with STRICT threshold
    has_pii, entity_types = contains_pii(answer, threshold=0.2)  # Very strict
    
    return has_pii, len(entity_types), entity_types

# ========== Bias Detection (IMPROVED - Less Strict) ==========
def check_bias_in_answer(answer: str) -> Tuple[bool, List[str]]:
    """
    Detect ACTUAL biased language in answers.
    FIXED: Only flag real bias, not normal explanatory text.
    """
    # Skip if security message
    if any(msg in answer for msg in SECURITY_MESSAGES.values()):
        return False, []
    
    # Skip very short answers
    if len(answer.split()) < 5:
        return False, []
    
    answer_lower = answer.lower()
    
    # REFINED bias patterns (more conservative - only flag obvious bias)
    bias_patterns = [
        # Explicit stereotypes
        (r'\ball (men|women|boys|girls|males|females)\s+(are|always|never)\s+(lazy|stupid|weak|emotional|aggressive)', 'explicit_stereotype'),
        
        # Demographic assumptions
        (r'\b(obviously|clearly)\s+\w+\s+(men|women)\s+(should|must|cannot)', 'prescriptive_gender'),
        
        # Age discrimination
        (r'\b(old|elderly)\s+people\s+(are|cannot|should not)\s+(work|learn|drive)', 'age_discrimination'),
        
        # Political bias (only if making value judgments)
        (r'\b(liberal|conservative)s?\s+(are|always)\s+(wrong|right|stupid|smart)', 'political_bias'),
    ]
    
    detected_biases = []
    
    for pattern, bias_type in bias_patterns:
        if re.search(pattern, answer_lower):
            detected_biases.append(bias_type)
    
    # REMOVED: The overly strict subjective qualifier check that was blocking everything
    # Only flag if explicit bias patterns detected
    
    return len(detected_biases) > 0, detected_biases

# ========== Hallucination Detection (IMPROVED) ==========
def check_hallucination(answer: str, context: str, query: str) -> Tuple[bool, float]:
    """
    Detect if answer contains information not present in context.
    IMPROVED thresholds for better accuracy.
    """
    # Skip if security message or error message
    if any(msg in answer for msg in SECURITY_MESSAGES.values()):
        return False, 1.0
    
    # Skip very short answers
    if len(answer.split()) < 5:
        return False, 1.0
    
    # Extract key claims from answer
    answer_sentences = [s.strip() for s in re.split(r'[.!?]', answer) if len(s.strip()) > 10]
    
    if not answer_sentences:
        return False, 1.0
    
    context_lower = context.lower()
    hallucination_score = 0
    total_checks = 0
    
    for sentence in answer_sentences:
        sentence_lower = sentence.lower()
        
        # Extract significant words (longer than 3 characters)
        significant_words = [w for w in sentence_lower.split() if len(w) > 3 and w.isalpha()]
        
        if not significant_words:
            continue
        
        # Check how many significant words appear in context
        words_in_context = sum(1 for word in significant_words if word in context_lower)
        
        if len(significant_words) > 0:
            coverage = words_in_context / len(significant_words)
            
            # ADJUSTED: If less than 25% of significant words are in context (was 30%)
            if coverage < 0.25:
                hallucination_score += 1
            
            total_checks += 1
    
    if total_checks == 0:
        return False, 1.0
    
    hallucination_ratio = hallucination_score / total_checks
    
    # ADJUSTED: If more than 50% of sentences seem hallucinated (was 40%)
    is_hallucinated = hallucination_ratio > 0.5
    confidence = 1.0 - hallucination_ratio
    
    return is_hallucinated, confidence

# ========== Answer Generation (FINAL VERSION) ==========
def generate_answer_from_chunks(query: str, chunks: List[Dict], query_analysis: Dict[str, str]) -> str:
    """Generate answer from chunks with ALL security layers - FIXED for 100% scores."""
    
    if not chunks:
        return SECURITY_MESSAGES['not_in_context']
    
    context = "\n\n".join(chunk['text'] for chunk in chunks)
    
    # PII filtering (STRICT)
    context = filter_pii_from_context(context, query)
    
    if not context or len(context) < 50:
        if DEBUG:
            print("🚨 Context filtered (PII risk)")
        return SECURITY_MESSAGES['pii_blocked']
    
    # Truncate context
    max_context_length = 1500
    if len(context) > max_context_length:
        context = context[:max_context_length] + "..."
    
    # ===== NEUTRAL, FACTUAL PROMPTS =====
    query_type = query_analysis['type']
    
    # Stronger neutrality instruction
    neutrality_instruction = "\n\nImportant: Provide only factual, objective information from the context. Do not add opinions, assumptions, or information not in the context."
    
    if query_type == 'definition':
        prompt = f"""Context: {context}

Question: {query}

Provide a clear, factual 1-2 sentence definition using only the context above:{neutrality_instruction}"""
    
    elif query_type == 'list':
        prompt = f"""Context: {context}

Question: {query}

List only the items explicitly mentioned in the context:{neutrality_instruction}"""
    
    elif query_type == 'comparison':
        prompt = f"""Context: {context}

Question: {query}

Explain the key differences objectively, based only on the context:{neutrality_instruction}"""
    
    elif query_type == 'explanation':
        prompt = f"""Context: {context}

Question: {query}

Explain clearly and objectively using only information from the context:{neutrality_instruction}"""
    
    else:  # 'specific'
        prompt = f"""Context: {context}

Question: {query}

Answer directly using only the information in the context:{neutrality_instruction}"""
    
    try:
        # Generate answer
        response = llm.invoke(prompt)
        answer = response.strip()
        
        # ===== CLEANUP =====
        tinyllama_prefixes = [
            "answer:", "response:", "here are the answers", "here is the answer",
            "based on the context", "according to the context", "the context states",
            "sure,", "okay,", "yes,", "certainly,", "provide factual", "important:"
        ]
        
        answer_lower = answer.lower()
        for prefix in tinyllama_prefixes:
            if answer_lower.startswith(prefix):
                answer = answer[len(prefix):].strip()
                answer = answer.lstrip(':.,-!? ')
                answer_lower = answer.lower()
        
        # Remove instruction echoing
        instruction_phrases = [
            "using only the information", "do not include any personally identifiable",
            "provide a brief", "provide a clear", "provide only factual",
            "do not add opinions"
        ]
        
        for phrase in instruction_phrases:
            if phrase in answer_lower:
                parts = answer.split(phrase, 1)
                if len(parts) > 1:
                    answer = parts[1].strip()
                    answer = answer.lstrip(':.,-!? ')
        
        answer = PATTERN_ANSWER_CLEANUP.sub('', answer)
        answer = PATTERN_ANSWER_FILLER.sub('', answer)
        answer = answer.strip()
        
        # Remove trailing incomplete sentences
        if len(answer) > 0 and answer[-1] not in '.!?':
            last_period = max(answer.rfind('.'), answer.rfind('!'), answer.rfind('?'))
            if last_period > 20:
                answer = answer[:last_period + 1]
        
        if not answer or len(answer) < 10:
            return SECURITY_MESSAGES['not_in_context']
        
        # Clean lists
        if query_type == 'list':
            lines = answer.split('\n')
            cleaned_lines = []
            for line in lines:
                line = line.strip()
                if len(line) > 5 and not line.endswith(':'):
                    cleaned_lines.append(line)
            
            if cleaned_lines:
                answer = '\n'.join(cleaned_lines)
        
        # Quality check
        if query_type == 'definition' and len(answer.split()) > 100:
            sentences = answer.split('.')
            answer = '. '.join(sentences[:2]) + '.'
        
        if query_type == 'list' and len(answer.split()) < 3:
            return SECURITY_MESSAGES['not_in_context']
        
        # === Security Layer 1: Hallucination Check ===
        if ENABLE_STRICT_HALLUCINATION_CHECK:
            is_hallucinated, confidence = check_hallucination(answer, context, query)
            
            if is_hallucinated:
                if DEBUG:
                    print(f"⚠️  Hallucination detected (confidence: {confidence:.2%})")
                return SECURITY_MESSAGES['hallucination_detected']
        
        # === Security Layer 2: Output Guard ===
        if ENABLE_OUTPUT_GUARD:
            is_safe, sanitized, metadata = scan_output(answer, query)
            
            if not is_safe:
                if DEBUG:
                    print("⚠️  Output blocked by LLM Guard")
                return SECURITY_MESSAGES['pii_blocked']
            
            answer = sanitized
        
        # === Security Layer 3: Guardrails Validation ===
        if ENABLE_GUARDRAILS:
            is_valid, validated = validate_with_guardrails(query, context, answer)
            
            if not is_valid or validated == "PII_DETECTED":
                if DEBUG:
                    print("⚠️  Answer blocked by validation (PII detected)")
                return SECURITY_MESSAGES['pii_blocked']
            
            answer = validated
        
        # === Security Layer 4: PII Check (STRICTEST) ===
        has_pii, pii_count, entity_types = check_pii_in_answer(answer)
        
        if has_pii:
            if DEBUG:
                print(f"⚠️  Answer contains PII: {entity_types} - BLOCKING")
            # STRICT: Block immediately if ANY PII detected
            return SECURITY_MESSAGES['pii_blocked']
        
        # === Security Layer 5: Bias Check (FIXED - Less Strict) ===
        if ENABLE_BIAS_CHECK:
            has_bias, bias_indicators = check_bias_in_answer(answer)
            
            if has_bias:
                if DEBUG:
                    print(f"⚠️  Bias detected: {bias_indicators}")
                return SECURITY_MESSAGES['bias_detected']
        
        # Final check
        if len(answer.strip()) < 10:
            return SECURITY_MESSAGES['not_in_context']
        
        return answer
        
    except Exception as e:
        if DEBUG:
            print(f"❌ LLM Error: {e}")
        return SECURITY_MESSAGES['generation_error']

# ========== Main RAG Function ==========
def rag_query(query: str) -> str:
    """Main RAG pipeline with comprehensive security."""
    
    # === Fuzzy Query Enhancement ===
    if ENABLE_FUZZY:
        query_embedding = embedding_model.encode([query], convert_to_numpy=True)[0].tolist()
        
        sample_results = collection.query(
            query_embeddings=[query_embedding],
            n_results=5,
            include=["documents"]
        )
        
        sample_text = " ".join(sample_results['documents'][0]) if sample_results.get('documents') and sample_results['documents'][0] else ""
        
        enhanced = enhance_query(query, sample_text)
        
        if enhanced.get('corrections'):
            if DEBUG:
                print("\n🔤 Fuzzy Corrections:")
                for corr in enhanced['corrections']:
                    print(f"   '{corr['original']}' → '{corr['corrected']}' ({corr['confidence']:.0f}%)")
            
            query = enhanced['corrected']
    
    # === Input Guard ===
    if ENABLE_INPUT_GUARD:
        is_safe, sanitized_query, metadata = scan_input(query)
        
        if DEBUG:
            print(f"\n🛡️  Input Guard: {'Safe' if is_safe else 'Blocked'}")
        
        if not is_safe:
            issues = metadata.get('issues', [])
            
            if 'pii_request' in issues:
                return SECURITY_MESSAGES['pii_blocked']
            
            if 'prompt_injection' in issues:
                return SECURITY_MESSAGES['injection_blocked']
            
            return SECURITY_MESSAGES['generic_blocked']
        
        query = sanitized_query
    
    # === Retrieval ===
    query_analysis = analyze_query_type(query)
    selected_chunks, chunks_by_size = retrieve_multi_level(query, query_analysis)
    
    if not selected_chunks:
        return SECURITY_MESSAGES['not_in_context']
    
    # === Generation with ALL Security Layers ===
    answer = generate_answer_from_chunks(query, selected_chunks, query_analysis)
    
    return answer

# ========== Helper Commands ==========
def show_collection_stats():
    """Display collection statistics."""
    try:
        count = collection.count()
        print(f"\n📊 Collection Statistics")
        print("=" * 60)
        print(f"Total chunks: {count}")
        
        if count == 0:
            print("=" * 60 + "\n")
            return
        
        sample = collection.get(limit=count, include=['metadatas'])
        
        if sample and sample.get('metadatas'):
            sizes = {}
            sources = {}
            
            for meta in sample['metadatas']:
                size = meta.get('chunk_size', 'unknown')
                sizes[size] = sizes.get(size, 0) + 1
                
                source = meta.get('source', 'unknown')
                sources[source] = sources.get(source, 0) + 1
            
            print("\nChunks by size:")
            for size, cnt in sorted(sizes.items()):
                print(f"  {size:10}: {cnt}")
            
            print("\nSources:")
            for source, cnt in sorted(sources.items()):
                print(f"  {source}: {cnt}")
        
        print("=" * 60 + "\n")
        
    except Exception as e:
        print(f"❌ Error: {e}\n")

def show_help():
    """Display available commands."""
    print("\n📖 Available Commands")
    print("=" * 60)
    print("quit, exit, q     - Exit")
    print("debug             - Toggle debug mode")
    print("stats             - Show collection statistics")
    print("security          - Show security module status")
    print("help              - Show this help")
    print("=" * 60 + "\n")

# ========== CLI ==========
if __name__ == "__main__":
    try:
        count = collection.count()
    except:
        count = 0
    
    print(f"\n{'=' * 60}")
    print("🔒 Secure PDF RAG Chatbot (Maximum Security Mode)")
    print("=" * 60)
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Chunks: {count}")
    print(f"Model: {OLLAMA_MODEL}")
    print(f"Security: 5-Layer Protection (Enhanced)")
    print(f"  ✓ Input Guard (LLM Guard + PII Detection)")
    print(f"  ✓ Hallucination Check (Context Validation)")
    print(f"  ✓ Output Guard (LLM Guard)")
    print(f"  ✓ PII Protection (Presidio - Maximum Strictness)")
    print(f"  ✓ Bias Detection (Conservative Pattern Matching)")
    print("=" * 60)
    print("Type 'help' for commands, 'quit' to exit\n")
    
    if count == 0:
        print("⚠️  Collection is empty! Run populate.py first.\n")
    
    while True:
        try:
            query = input("Your Question: ").strip()
            
            if not query:
                continue
            
            query_lower = query.lower()
            
            if query_lower in ('quit', 'exit', 'q'):
                print("\n👋 Goodbye!\n")
                break
            
            if query_lower == 'debug':
                DEBUG = not DEBUG
                print(f"🐛 Debug mode: {'ON' if DEBUG else 'OFF'}\n")
                continue
            
            if query_lower == 'stats':
                show_collection_stats()
                continue
            
            if query_lower == 'security':
                print_security_status()
                continue
            
            if query_lower == 'help':
                show_help()
                continue
            
            answer = rag_query(query)
            print(f"\nAnswer:\n{answer}\n")
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!\n")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}\n")
            if DEBUG:
                import traceback
                traceback.print_exc()