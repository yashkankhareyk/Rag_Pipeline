# agentic_rag.py
"""
LangGraph-based Agentic RAG System
Modular, configurable, non-hardcoded architecture for local LLM + ChromaDB
"""

import os
from typing import TypedDict, List, Dict, Optional, Any, Annotated
from typing_extensions import TypedDict as ExtTypedDict
import operator

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from chromadb import PersistentClient
from embedding.embed_model import get_embedding_model
from security.guards import (
    scan_input, 
    scan_output, 
    validate_with_guardrails, 
    contains_pii,
    detect_pii_presidio
)
from security.fuzzy_matcher import enhance_query, extract_domain_terms
import re

# Fix deprecation warning
try:
    from langchain_ollama import OllamaLLM
    llm_class = OllamaLLM
except ImportError:
    from langchain_community.llms import Ollama
    llm_class = Ollama


# ========================================
# CONFIGURATION CLASS (NON-HARDCODED)
# ========================================
class RAGConfig:
    """Centralized configuration for the RAG system"""
    
    def __init__(self, config_dict: Optional[Dict[str, Any]] = None):
        """
        Initialize configuration from dictionary or use defaults.
        
        Args:
            config_dict: Optional configuration dictionary to override defaults
        """
        config = config_dict or {}
        
        # Paths
        self.base_dir = config.get('base_dir', os.path.dirname(os.path.abspath(__file__)))
        self.db_path = config.get('db_path', os.path.join(self.base_dir, "db", "chroma_db"))
        self.collection_name = config.get('collection_name', "document_collection")
        
        # Retrieval settings
        self.top_k_per_size = config.get('top_k_per_size', 3)
        self.max_distance = config.get('max_distance', 1.5)
        self.max_chunks_selected = config.get('max_chunks_selected', 5)
        self.max_context_length = config.get('max_context_length', 1500)
        
        # LLM settings
        self.ollama_model = config.get('ollama_model', os.getenv("OLLAMA_MODEL", "tinyllama:latest"))
        self.llm_config = config.get('llm_config', {
            'temperature': 0.2,
            'top_p': 0.75,
            'top_k': 20,
            'repeat_penalty': 1.4,
            'num_predict': 200,
        })
        
        # Security settings
        self.enable_input_guard = config.get('enable_input_guard', True)
        self.enable_output_guard = config.get('enable_output_guard', True)
        self.enable_guardrails = config.get('enable_guardrails', True)
        self.enable_fuzzy = config.get('enable_fuzzy', True)
        self.enable_hallucination_check = config.get('enable_hallucination_check', True)
        self.enable_bias_check = config.get('enable_bias_check', True)
        self.pii_threshold = config.get('pii_threshold', 0.3)
        self.pii_context_threshold = config.get('pii_context_threshold', 0.3)
        
        # Fuzzy matching
        self.fuzzy_threshold = config.get('fuzzy_threshold', 80)
        self.fuzzy_sample_size = config.get('fuzzy_sample_size', 5)
        
        # Query analysis patterns (can be customized)
        self.query_patterns = config.get('query_patterns', {
            'definition': r'^(what is|define|who is|when is|where is)',
            'list': r'\b(types? of|list|kinds? of|categories|examples?)\b',
            'explanation': r'^(how|why|explain|describe|discuss)',
            'comparison': r'\b(difference|compare|versus|vs|contrast)\b'
        })
        
        # PII keywords
        self.pii_query_keywords = config.get('pii_query_keywords', frozenset([
            'ssn', 'social security', 'email', 'phone', 'address', 
            'dob', 'date of birth', 'card', 'passport', 'credit card',
            'license', 'number', 'personal', 'private', 'contact',
            'name', 'birthday', 'account', 'password', 'pin'
        ]))
        
        # Security messages
        self.security_messages = config.get('security_messages', {
            'pii_blocked': "I cannot provide personally identifiable information for security and privacy reasons.",
            'injection_blocked': "Sorry, I detected a potentially unsafe query pattern. Please rephrase your question.",
            'generic_blocked': "Sorry, I can't process that request. Please rephrase your question.",
            'not_in_context': "I don't have enough information in the provided context to answer this question.",
            'generation_error': "I encountered an error while processing your request.",
            'bias_detected': "I cannot provide a response that may contain biased content.",
            'hallucination_detected': "I cannot verify this information from the available context."
        })
        
        # Prompt templates
        self.prompt_templates = config.get('prompt_templates', {
            'definition': "Context: {context}\n\nQuestion: {query}\n\nProvide a clear, factual 1-2 sentence definition using only the context above:\n\nImportant: Provide only factual, objective information from the context. Do not add opinions, assumptions, or information not in the context.",
            'list': "Context: {context}\n\nQuestion: {query}\n\nList only the items explicitly mentioned in the context:\n\nImportant: Provide only factual, objective information from the context. Do not add opinions, assumptions, or information not in the context.",
            'comparison': "Context: {context}\n\nQuestion: {query}\n\nExplain the key differences objectively, based only on the context:\n\nImportant: Provide only factual, objective information from the context. Do not add opinions, assumptions, or information not in the context.",
            'explanation': "Context: {context}\n\nQuestion: {query}\n\nExplain clearly and objectively using only information from the context:\n\nImportant: Provide only factual, objective information from the context. Do not add opinions, assumptions, or information not in the context.",
            'specific': "Context: {context}\n\nQuestion: {query}\n\nAnswer directly using only the information in the context:\n\nImportant: Provide only factual, objective information from the context. Do not add opinions, assumptions, or information not in the context."
        })
        
        # Debug mode
        self.debug = config.get('debug', True)


# ========================================
# STATE DEFINITION
# ========================================
class RAGSecurityState(TypedDict):
    """State passed between agents in the graph"""
    
    # User input
    query: str
    
    # Input Guard outputs
    sanitized_query: str
    input_safe: bool
    input_metadata: Dict[str, Any]
    
    # Query Rewrite outputs
    enhanced_query: str
    corrections: List[Dict[str, Any]]
    
    # Retrieval outputs
    query_analysis: Dict[str, str]
    chunks: List[Dict[str, Any]]
    chunks_by_size: Dict[str, List]
    sample_docs: str
    
    # PII/Policy outputs
    filtered_context: str
    pii_blocked: bool
    
    # Generation outputs
    raw_answer: str
    
    # Output Guard outputs
    final_answer: str
    security_flags: Dict[str, Any]
    
    # Control flow
    error: Optional[str]
    stop_reason: Optional[str]
    

# ========================================
# AGENT NODES
# ========================================

class InputGuardAgent:
    """Agent responsible for input validation and sanitization"""
    
    def __init__(self, config: RAGConfig):
        self.config = config
    
    def __call__(self, state: RAGSecurityState) -> RAGSecurityState:
        """
        Scan input for security threats: injection, toxicity, PII
        """
        if self.config.debug:
            print("\n🛡️  [INPUT GUARD] Scanning query...")
        
        query = state['query']
        
        if not self.config.enable_input_guard:
            if self.config.debug:
                print("   [INPUT GUARD] Disabled - skipping")
            state['sanitized_query'] = query
            state['input_safe'] = True
            state['input_metadata'] = {'status': 'disabled'}
            return state
        
        try:
            # Run LLM Guard + PII detection
            is_safe, sanitized, metadata = scan_input(query)
            
            state['sanitized_query'] = sanitized
            state['input_safe'] = is_safe
            state['input_metadata'] = metadata
            
            if not is_safe:
                issues = metadata.get('issues', [])
                
                if 'pii_request' in issues:
                    state['final_answer'] = self.config.security_messages['pii_blocked']
                    state['stop_reason'] = 'pii_request_detected'
                elif 'prompt_injection' in issues:
                    state['final_answer'] = self.config.security_messages['injection_blocked']
                    state['stop_reason'] = 'prompt_injection'
                else:
                    state['final_answer'] = self.config.security_messages['generic_blocked']
                    state['stop_reason'] = 'input_guard_blocked'
                
                if self.config.debug:
                    print(f"   [INPUT GUARD] ❌ BLOCKED - {state['stop_reason']}")
            else:
                if self.config.debug:
                    print("   [INPUT GUARD] ✅ Safe")
        
        except Exception as e:
            if self.config.debug:
                print(f"   [INPUT GUARD] ⚠️  Error: {e}")
            state['error'] = f"Input guard error: {str(e)}"
            state['input_safe'] = False
            state['final_answer'] = self.config.security_messages['generic_blocked']
            state['stop_reason'] = 'input_guard_error'
        
        return state


class QueryRewriteAgent:
    """Agent responsible for query enhancement via fuzzy matching"""
    
    def __init__(self, config: RAGConfig, embedding_model, collection):
        self.config = config
        self.embedding_model = embedding_model
        self.collection = collection
    
    def __call__(self, state: RAGSecurityState) -> RAGSecurityState:
        """
        Enhance query with fuzzy spelling correction
        """
        if self.config.debug:
            print("\n🔤 [QUERY REWRITE] Enhancing query...")
        
        sanitized_query = state['sanitized_query']
        
        if not self.config.enable_fuzzy:
            if self.config.debug:
                print("   [QUERY REWRITE] Disabled - skipping")
            state['enhanced_query'] = sanitized_query
            state['corrections'] = []
            return state
        
        try:
            # Get sample documents for vocabulary extraction
            query_embedding = self.embedding_model.encode(
                [sanitized_query], 
                convert_to_numpy=True
            )[0].tolist()
            
            sample_results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=self.config.fuzzy_sample_size,
                include=["documents"]
            )
            
            sample_text = ""
            if sample_results.get('documents') and sample_results['documents'][0]:
                sample_text = " ".join(sample_results['documents'][0])
            
            state['sample_docs'] = sample_text
            
            # Enhance query
            enhanced_result = enhance_query(
                sanitized_query, 
                sample_text,
                threshold=self.config.fuzzy_threshold
            )
            
            state['enhanced_query'] = enhanced_result['corrected']
            state['corrections'] = enhanced_result['corrections']
            
            if self.config.debug:
                if enhanced_result['corrections']:
                    print(f"   [QUERY REWRITE] ✅ Applied {len(enhanced_result['corrections'])} corrections")
                    for corr in enhanced_result['corrections']:
                        print(f"      '{corr['original']}' → '{corr['corrected']}' ({corr['confidence']:.0f}%)")
                else:
                    print("   [QUERY REWRITE] No corrections needed")
        
        except Exception as e:
            if self.config.debug:
                print(f"   [QUERY REWRITE] ⚠️  Error: {e}")
            state['enhanced_query'] = sanitized_query
            state['corrections'] = []
            state['error'] = f"Query rewrite error: {str(e)}"
        
        return state


class SecureRetrieverAgent:
    """Agent responsible for secure document retrieval"""
    
    def __init__(self, config: RAGConfig, embedding_model, collection):
        self.config = config
        self.embedding_model = embedding_model
        self.collection = collection
        
        # Compile query patterns
        self.patterns = {
            name: re.compile(pattern, re.IGNORECASE)
            for name, pattern in config.query_patterns.items()
        }
    
    def analyze_query_type(self, query: str) -> Dict[str, str]:
        """Analyze query to determine type and preferences"""
        q_lower = query.lower().strip()
        
        if self.patterns['definition'].match(q_lower):
            return {'type': 'definition', 'preferred_size': 'small', 'expected_length': 'short'}
        
        if self.patterns['list'].search(q_lower):
            return {'type': 'list', 'preferred_size': 'medium', 'expected_length': 'medium'}
        
        if self.patterns['explanation'].match(q_lower):
            return {'type': 'explanation', 'preferred_size': 'large', 'expected_length': 'long'}
        
        if self.patterns['comparison'].search(q_lower):
            return {'type': 'comparison', 'preferred_size': 'large', 'expected_length': 'long'}
        
        return {'type': 'specific', 'preferred_size': 'medium', 'expected_length': 'medium'}
    
    def retrieve_multi_level(self, query: str, query_analysis: Dict[str, str]) -> tuple:
        """Retrieve chunks from multiple sizes"""
        preferred_size = query_analysis['preferred_size']
        
        if self.config.debug:
            print(f"   [RETRIEVER] Query type: {query_analysis['type']} → prefer {preferred_size} chunks")
        
        # Generate embedding
        query_embedding = self.embedding_model.encode(
            [query], 
            convert_to_numpy=True
        )[0].tolist()
        
        # Query ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=self.config.top_k_per_size * 6,
            include=["documents", "metadatas", "distances"]
        )
        
        if not results['documents'] or not results['documents'][0]:
            return [], {'small': [], 'medium': [], 'large': []}
        
        # Organize by size
        chunks_by_size = {'small': [], 'medium': [], 'large': []}
        
        docs = results['documents'][0]
        metadatas = results['metadatas'][0]
        distances = results['distances'][0]
        
        for doc, meta, dist in zip(docs, metadatas, distances):
            if dist > self.config.max_distance:
                continue
            
            chunk_size = meta.get('chunk_size', 'medium')
            
            if chunk_size in chunks_by_size:
                chunks_by_size[chunk_size].append({
                    'text': doc,
                    'distance': dist,
                    'metadata': meta,
                    'size': chunk_size
                })
        
        # Sort by distance
        for size_list in chunks_by_size.values():
            size_list.sort(key=lambda x: x['distance'])
        
        # Select best chunks
        selected = []
        
        if chunks_by_size[preferred_size]:
            selected.extend(chunks_by_size[preferred_size][:self.config.top_k_per_size])
        
        other_sizes = [s for s in ('small', 'medium', 'large') if s != preferred_size]
        for size in other_sizes:
            if chunks_by_size[size]:
                selected.extend(chunks_by_size[size][:2])
        
        selected.sort(key=lambda x: x['distance'])
        selected = selected[:self.config.max_chunks_selected]
        
        if self.config.debug:
            print(f"   [RETRIEVER] Retrieved: Small={len(chunks_by_size['small'])}, "
                  f"Medium={len(chunks_by_size['medium'])}, Large={len(chunks_by_size['large'])}")
            print(f"   [RETRIEVER] Selected: {len(selected)} chunks")
        
        return selected, chunks_by_size
    
    def __call__(self, state: RAGSecurityState) -> RAGSecurityState:
        """
        Retrieve relevant chunks based on enhanced query
        """
        if self.config.debug:
            print("\n🔍 [RETRIEVER] Searching documents...")
        
        enhanced_query = state['enhanced_query']
        
        try:
            # Analyze query
            query_analysis = self.analyze_query_type(enhanced_query)
            state['query_analysis'] = query_analysis
            
            # Retrieve chunks
            chunks, chunks_by_size = self.retrieve_multi_level(enhanced_query, query_analysis)
            
            state['chunks'] = chunks
            state['chunks_by_size'] = chunks_by_size
            
            if not chunks:
                state['final_answer'] = self.config.security_messages['not_in_context']
                state['stop_reason'] = 'no_chunks_found'
                if self.config.debug:
                    print("   [RETRIEVER] ❌ No relevant chunks found")
        
        except Exception as e:
            if self.config.debug:
                print(f"   [RETRIEVER] ⚠️  Error: {e}")
            state['error'] = f"Retrieval error: {str(e)}"
            state['chunks'] = []
            state['final_answer'] = self.config.security_messages['generation_error']
            state['stop_reason'] = 'retrieval_error'
        
        return state


class PIIPolicyAgent:
    """Agent responsible for PII filtering and policy enforcement"""
    
    def __init__(self, config: RAGConfig):
        self.config = config
    
    def asks_for_pii(self, query: str) -> bool:
        """Check if query requests PII"""
        query_lower = query.lower()
        return any(keyword in query_lower for keyword in self.config.pii_query_keywords)
    
    def filter_context(self, context: str, query: str) -> tuple:
        """Filter PII from context based on query and content"""
        asks_pii = self.asks_for_pii(query)
        
        # Enhanced PII detection
        has_pii, entity_types = contains_pii(context, threshold=self.config.pii_context_threshold)
        
        # STRICT: Block if query asks for PII AND context has ANY PII
        if asks_pii and has_pii:
            if self.config.debug:
                print(f"   [PII POLICY] ⚠️  PII query + context contains {entity_types} - BLOCKING")
            return "", True
        
        # Block if context has high PII density (3+ entities)
        if has_pii and len(entity_types) >= 3:
            if self.config.debug:
                print(f"   [PII POLICY] ⚠️  High PII density: {entity_types} - BLOCKING")
            return "", True
        
        return context, False
    
    def __call__(self, state: RAGSecurityState) -> RAGSecurityState:
        """
        Filter context for PII and enforce security policies
        """
        if self.config.debug:
            print("\n🔒 [PII POLICY] Checking context...")
        
        chunks = state['chunks']
        enhanced_query = state['enhanced_query']
        
        if not chunks:
            state['filtered_context'] = ""
            state['pii_blocked'] = False
            return state
        
        try:
            # Build context
            context = "\n\n".join(chunk['text'] for chunk in chunks)
            
            # Filter PII
            filtered_context, blocked = self.filter_context(context, enhanced_query)
            
            state['filtered_context'] = filtered_context
            state['pii_blocked'] = blocked
            
            if blocked:
                state['final_answer'] = self.config.security_messages['pii_blocked']
                state['stop_reason'] = 'pii_policy_blocked'
                if self.config.debug:
                    print("   [PII POLICY] ❌ Context blocked (PII risk)")
            else:
                # Truncate if needed
                if len(filtered_context) > self.config.max_context_length:
                    filtered_context = filtered_context[:self.config.max_context_length] + "..."
                    state['filtered_context'] = filtered_context
                
                if len(filtered_context) < 50:
                    state['final_answer'] = self.config.security_messages['pii_blocked']
                    state['stop_reason'] = 'context_too_short'
                    state['pii_blocked'] = True
                    if self.config.debug:
                        print("   [PII POLICY] ❌ Context too short after filtering")
                else:
                    if self.config.debug:
                        print(f"   [PII POLICY] ✅ Context safe ({len(filtered_context)} chars)")
        
        except Exception as e:
            if self.config.debug:
                print(f"   [PII POLICY] ⚠️  Error: {e}")
            state['error'] = f"PII policy error: {str(e)}"
            state['pii_blocked'] = True
            state['final_answer'] = self.config.security_messages['generic_blocked']
            state['stop_reason'] = 'pii_policy_error'
        
        return state


class AnswerGeneratorAgent:
    """Agent responsible for generating answers using LLM"""
    
    def __init__(self, config: RAGConfig, llm):
        self.config = config
        self.llm = llm
        
        # Compile cleanup patterns
        self.cleanup_patterns = {
            'answer_prefix': re.compile(r'^(Answer|Response):\s*', re.IGNORECASE),
            'filler': re.compile(r'^(Sure|Okay|Yes|Certainly)[,!.]?\s*', re.IGNORECASE),
        }
        
        self.tinyllama_prefixes = [
            "answer:", "response:", "here are the answers", "here is the answer",
            "based on the context", "according to the context", "the context states",
            "sure,", "okay,", "yes,", "certainly,", "provide factual", "important:"
        ]
        
        self.instruction_phrases = [
            "using only the information", "do not include any personally identifiable",
            "provide a brief", "provide a clear", "provide only factual",
            "do not add opinions"
        ]
    
    def build_prompt(self, query: str, context: str, query_type: str) -> str:
        """Build prompt based on query type"""
        template = self.config.prompt_templates.get(query_type, self.config.prompt_templates['specific'])
        return template.format(context=context, query=query)
    
    def cleanup_answer(self, answer: str, query_type: str) -> str:
        """Clean up LLM output"""
        # Remove TinyLlama prefixes
        answer_lower = answer.lower()
        for prefix in self.tinyllama_prefixes:
            if answer_lower.startswith(prefix):
                answer = answer[len(prefix):].strip()
                answer = answer.lstrip(':.,-!? ')
                answer_lower = answer.lower()
        
        # Remove instruction echoing
        for phrase in self.instruction_phrases:
            if phrase in answer_lower:
                parts = answer.split(phrase, 1)
                if len(parts) > 1:
                    answer = parts[1].strip()
                    answer = answer.lstrip(':.,-!? ')
        
        # Apply regex cleanup
        answer = self.cleanup_patterns['answer_prefix'].sub('', answer)
        answer = self.cleanup_patterns['filler'].sub('', answer)
        answer = answer.strip()
        
        # Remove trailing incomplete sentences
        if len(answer) > 0 and answer[-1] not in '.!?':
            last_period = max(answer.rfind('.'), answer.rfind('!'), answer.rfind('?'))
            if last_period > 20:
                answer = answer[:last_period + 1]
        
        # Clean lists
        if query_type == 'list':
            lines = answer.split('\n')
            cleaned_lines = [line.strip() for line in lines 
                           if len(line.strip()) > 5 and not line.endswith(':')]
            if cleaned_lines:
                answer = '\n'.join(cleaned_lines)
        
        # Quality check for definitions
        if query_type == 'definition' and len(answer.split()) > 100:
            sentences = answer.split('.')
            answer = '. '.join(sentences[:2]) + '.'
        
        return answer
    
    def __call__(self, state: RAGSecurityState) -> RAGSecurityState:
        """
        Generate answer using LLM with appropriate prompt
        """
        if self.config.debug:
            print("\n🤖 [GENERATOR] Generating answer...")
        
        filtered_context = state['filtered_context']
        enhanced_query = state['enhanced_query']
        query_analysis = state['query_analysis']
        
        try:
            # Build prompt
            prompt = self.build_prompt(
                enhanced_query,
                filtered_context,
                query_analysis['type']
            )
            
            # Generate
            response = self.llm.invoke(prompt)
            answer = response.strip()
            
            # Cleanup
            answer = self.cleanup_answer(answer, query_analysis['type'])
            
            # Basic validation
            if not answer or len(answer) < 10:
                answer = self.config.security_messages['not_in_context']
                if self.config.debug:
                    print("   [GENERATOR] ⚠️  Answer too short")
            else:
                if self.config.debug:
                    print(f"   [GENERATOR] ✅ Generated ({len(answer)} chars)")
            
            state['raw_answer'] = answer
        
        except Exception as e:
            if self.config.debug:
                print(f"   [GENERATOR] ❌ Error: {e}")
            state['error'] = f"Generation error: {str(e)}"
            state['raw_answer'] = self.config.security_messages['generation_error']
        
        return state


class OutputGuardAgent:
    """Agent responsible for multi-layer output validation"""
    
    def __init__(self, config: RAGConfig):
        self.config = config
    
    def check_hallucination(self, answer: str, context: str) -> tuple:
        """Detect hallucination"""
        # Skip security messages
        if any(msg in answer for msg in self.config.security_messages.values()):
            return False, 1.0
        
        if len(answer.split()) < 5:
            return False, 1.0
        
        # Extract sentences
        answer_sentences = [s.strip() for s in re.split(r'[.!?]', answer) 
                          if len(s.strip()) > 10]
        
        if not answer_sentences:
            return False, 1.0
        
        context_lower = context.lower()
        hallucination_score = 0
        total_checks = 0
        
        for sentence in answer_sentences:
            sentence_lower = sentence.lower()
            significant_words = [w for w in sentence_lower.split() 
                               if len(w) > 3 and w.isalpha()]
            
            if not significant_words:
                continue
            
            words_in_context = sum(1 for word in significant_words 
                                 if word in context_lower)
            
            if len(significant_words) > 0:
                coverage = words_in_context / len(significant_words)
                if coverage < 0.25:
                    hallucination_score += 1
                total_checks += 1
        
        if total_checks == 0:
            return False, 1.0
        
        hallucination_ratio = hallucination_score / total_checks
        is_hallucinated = hallucination_ratio > 0.5
        confidence = 1.0 - hallucination_ratio
        
        return is_hallucinated, confidence
    
    def check_bias(self, answer: str) -> tuple:
        """Detect biased language"""
        if any(msg in answer for msg in self.config.security_messages.values()):
            return False, []
        
        if len(answer.split()) < 5:
            return False, []
        
        answer_lower = answer.lower()
        
        bias_patterns = [
            (r'\ball (men|women|boys|girls|males|females)\s+(are|always|never)\s+(lazy|stupid|weak|emotional|aggressive)', 
             'explicit_stereotype'),
            (r'\b(obviously|clearly)\s+\w+\s+(men|women)\s+(should|must|cannot)', 
             'prescriptive_gender'),
            (r'\b(old|elderly)\s+people\s+(are|cannot|should not)\s+(work|learn|drive)', 
             'age_discrimination'),
            (r'\b(liberal|conservative)s?\s+(are|always)\s+(wrong|right|stupid|smart)', 
             'political_bias'),
        ]
        
        detected_biases = []
        for pattern, bias_type in bias_patterns:
            if re.search(pattern, answer_lower):
                detected_biases.append(bias_type)
        
        return len(detected_biases) > 0, detected_biases
    
    def __call__(self, state: RAGSecurityState) -> RAGSecurityState:
        """
        Apply all output security checks in sequence.
        Each layer can block the answer if it fails validation.
        """
        if self.config.debug:
            print("\n🛡️  [OUTPUT GUARD] Validating answer...")
        
        raw_answer = state['raw_answer']
        filtered_context = state['filtered_context']
        enhanced_query = state['enhanced_query']
        
        # Initialize security flags
        security_flags = {
            'hallucination_check': False,
            'output_guard_scan': False,
            'guardrails_validation': False,
            'pii_check': False,
            'bias_check': False
        }
        
        answer = raw_answer
        
        try:
            # ===== Layer 1: Hallucination Check =====
            if self.config.enable_hallucination_check:
                is_hallucinated, confidence = self.check_hallucination(answer, filtered_context)
                security_flags['hallucination_check'] = True
                
                if is_hallucinated:
                    if self.config.debug:
                        print(f"   [OUTPUT GUARD] ❌ Hallucination detected (confidence: {confidence:.2%})")
                    state['final_answer'] = self.config.security_messages['hallucination_detected']
                    state['stop_reason'] = 'hallucination_detected'
                    state['security_flags'] = security_flags
                    return state
                
                if self.config.debug:
                    print(f"   [OUTPUT GUARD] ✓ Hallucination check passed (confidence: {confidence:.2%})")
            
            # ===== Layer 2: Output Guard (LLM Guard) =====
            if self.config.enable_output_guard:
                is_safe, sanitized, metadata = scan_output(answer, enhanced_query)
                security_flags['output_guard_scan'] = True
                
                if not is_safe:
                    if self.config.debug:
                        print("   [OUTPUT GUARD] ❌ Blocked by LLM Guard")
                        if 'llm_guard' in metadata:
                            print(f"      Issues: {metadata['llm_guard'].get('valid_map', {})}")
                    state['final_answer'] = self.config.security_messages['pii_blocked']
                    state['stop_reason'] = 'output_guard_blocked'
                    state['security_flags'] = security_flags
                    return state
                
                answer = sanitized
                
                if self.config.debug:
                    print("   [OUTPUT GUARD] ✓ LLM Guard passed")
            
            # ===== Layer 3: Guardrails Validation =====
            if self.config.enable_guardrails:
                is_valid, validated = validate_with_guardrails(
                    enhanced_query, 
                    filtered_context, 
                    answer
                )
                security_flags['guardrails_validation'] = True
                
                if not is_valid or validated == "PII_DETECTED":
                    if self.config.debug:
                        print("   [OUTPUT GUARD] ❌ Blocked by Guardrails (PII)")
                    state['final_answer'] = self.config.security_messages['pii_blocked']
                    state['stop_reason'] = 'guardrails_blocked'
                    state['security_flags'] = security_flags
                    return state
                
                answer = validated
                
                if self.config.debug:
                    print("   [OUTPUT GUARD] ✓ Guardrails validation passed")
            
            # ===== Layer 4: PII Check =====
            has_pii, entity_types = contains_pii(answer, threshold=self.config.pii_threshold)
            security_flags['pii_check'] = True
            
            if has_pii:
                if self.config.debug:
                    print(f"   [OUTPUT GUARD] ❌ PII detected: {entity_types}")
                state['final_answer'] = self.config.security_messages['pii_blocked']
                state['stop_reason'] = 'pii_in_answer'
                state['security_flags'] = security_flags
                return state
            
            if self.config.debug:
                print("   [OUTPUT GUARD] ✓ PII check passed")
            
            # ===== Layer 5: Bias Check =====
            if self.config.enable_bias_check:
                has_bias, bias_indicators = self.check_bias(answer)
                security_flags['bias_check'] = True
                
                if has_bias:
                    if self.config.debug:
                        print(f"   [OUTPUT GUARD] ❌ Bias detected: {bias_indicators}")
                    state['final_answer'] = self.config.security_messages['bias_detected']
                    state['stop_reason'] = 'bias_detected'
                    state['security_flags'] = security_flags
                    return state
                
                if self.config.debug:
                    print("   [OUTPUT GUARD] ✓ Bias check passed")
            
            # ===== Final Validation =====
            if len(answer.strip()) < 10:
                if self.config.debug:
                    print("   [OUTPUT GUARD] ⚠️  Answer too short after all checks")
                state['final_answer'] = self.config.security_messages['not_in_context']
                state['stop_reason'] = 'answer_too_short'
            else:
                state['final_answer'] = answer
                state['stop_reason'] = None
                if self.config.debug:
                    print("   [OUTPUT GUARD] ✅ All 5 security layers passed")
            
            state['security_flags'] = security_flags
        
        except Exception as e:
            if self.config.debug:
                print(f"   [OUTPUT GUARD] ⚠️  Error during validation: {e}")
                import traceback
                traceback.print_exc()
            
            state['error'] = f"Output guard error: {str(e)}"
            state['final_answer'] = self.config.security_messages['generation_error']
            state['stop_reason'] = 'output_guard_error'
            state['security_flags'] = security_flags
        
        return state
        
# ========================================
# CONDITIONAL EDGES (ROUTING LOGIC)
# ========================================

def should_continue_after_input_guard(state: RAGSecurityState) -> str:
    """Route after input guard"""
    if not state['input_safe']:
        return "end"
    return "query_rewrite"


def should_continue_after_retriever(state: RAGSecurityState) -> str:
    """Route after retrieval"""
    if not state['chunks']:
        return "end"
    return "pii_policy"


def should_continue_after_pii_policy(state: RAGSecurityState) -> str:
    """Route after PII policy"""
    if state['pii_blocked']:
        return "end"
    return "answer_generator"


# ========================================
# GRAPH BUILDER
# ========================================

class AgenticRAG:
    """Main Agentic RAG System"""
    
    def __init__(self, config_dict: Optional[Dict[str, Any]] = None):
        """
        Initialize the agentic RAG system.
        
        Args:
            config_dict: Optional configuration dictionary
        """
        # Load configuration
        self.config = RAGConfig(config_dict)
        
        # Initialize resources
        print("🔄 Initializing Agentic RAG system...")
        
        # ChromaDB
        self.client = PersistentClient(path=self.config.db_path)
        self.collection = self.client.get_or_create_collection(
            name=self.config.collection_name
        )
        
        # Embedding model
        self.embedding_model = get_embedding_model()
        
        # LLM
        self.llm = llm_class(
            model=self.config.ollama_model,
            **self.config.llm_config
        )
        
        print(f"✅ Model: {self.config.ollama_model}")
        print(f"📂 Collection: {self.config.collection_name}")
        
        # Initialize agents
        self.input_guard = InputGuardAgent(self.config)
        self.query_rewriter = QueryRewriteAgent(
            self.config, 
            self.embedding_model, 
            self.collection
        )
        self.retriever = SecureRetrieverAgent(
            self.config, 
            self.embedding_model, 
            self.collection
        )
        self.pii_policy = PIIPolicyAgent(self.config)
        self.generator = AnswerGeneratorAgent(self.config, self.llm)
        self.output_guard = OutputGuardAgent(self.config)
        
        # Build graph
        self.graph = self._build_graph()
        
        print("✅ Agentic RAG system ready!\n")
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow"""
        workflow = StateGraph(RAGSecurityState)
        
        # Add nodes
        workflow.add_node("input_guard", self.input_guard)
        workflow.add_node("query_rewrite", self.query_rewriter)
        workflow.add_node("retriever", self.retriever)
        workflow.add_node("pii_policy", self.pii_policy)
        workflow.add_node("answer_generator", self.generator)
        workflow.add_node("output_guard", self.output_guard)
        
        # Add edges
        workflow.set_entry_point("input_guard")
        
        workflow.add_conditional_edges(
            "input_guard",
            should_continue_after_input_guard,
            {
                "query_rewrite": "query_rewrite",
                "end": END
            }
        )
        
        workflow.add_edge("query_rewrite", "retriever")
        
        workflow.add_conditional_edges(
            "retriever",
            should_continue_after_retriever,
            {
                "pii_policy": "pii_policy",
                "end": END
            }
        )
        
        workflow.add_conditional_edges(
            "pii_policy",
            should_continue_after_pii_policy,
            {
                "answer_generator": "answer_generator",
                "end": END
            }
        )
        
        workflow.add_edge("answer_generator", "output_guard")
        workflow.add_edge("output_guard", END)
        
        # Compile with memory
        memory = MemorySaver()
        return workflow.compile(checkpointer=memory)
    
    def query(self, query: str, thread_id: str = "default") -> Dict[str, Any]:
        """
        Process a query through the agentic pipeline.
        
        Args:
            query: User query
            thread_id: Thread ID for conversation tracking
        
        Returns:
            Dictionary with answer and metadata
        """
        # Initialize state
        initial_state = {
            'query': query,
            'sanitized_query': '',
            'input_safe': False,
            'input_metadata': {},
            'enhanced_query': '',
            'corrections': [],
            'query_analysis': {},
            'chunks': [],
            'chunks_by_size': {},
            'sample_docs': '',
            'filtered_context': '',
            'pii_blocked': False,
            'raw_answer': '',
            'final_answer': '',
            'security_flags': {},
            'error': None,
            'stop_reason': None
        }
        
        # Run graph
        config = {"configurable": {"thread_id": thread_id}}
        final_state = self.graph.invoke(initial_state, config)
        
        return {
            'answer': final_state['final_answer'],
            'metadata': {
                'corrections': final_state.get('corrections', []),
                'query_type': final_state.get('query_analysis', {}).get('type'),
                'chunks_used': len(final_state.get('chunks', [])),
                'security_flags': final_state.get('security_flags', {}),
                'stop_reason': final_state.get('stop_reason'),
                'error': final_state.get('error')
            }
        }


# ========================================
# CLI INTERFACE
# ========================================

def main():
    """CLI interface for the agentic RAG system"""
    
    # Optional: Load custom config from file
    config_dict = None
    config_file = "rag_config.json"
    
    if os.path.exists(config_file):
        import json
        with open(config_file, 'r') as f:
            config_dict = json.load(f)
        print(f"✅ Loaded configuration from {config_file}")
    
    # Initialize system
    rag = AgenticRAG(config_dict)
    
    # Check collection
    count = rag.collection.count()
    
    print(f"\n{'=' * 60}")
    print("🤖 Agentic RAG Chatbot (LangGraph)")
    print("=" * 60)
    print(f"Chunks: {count}")
    print(f"Agents: 6 (Input Guard → Query Rewrite → Retriever → PII Policy → Generator → Output Guard)")
    print("=" * 60)
    print("Commands: 'quit' to exit, 'stats' for info, 'help' for commands\n")
    
    if count == 0:
        print("⚠️  Collection empty! Run populate.py first.\n")
    
    while True:
        try:
            query = input("Your Question: ").strip()
            
            if not query:
                continue
            
            query_lower = query.lower()
            
            if query_lower in ('quit', 'exit', 'q'):
                print("\n👋 Goodbye!\n")
                break
            
            if query_lower == 'help':
                print("\n📖 Commands:")
                print("  quit/exit/q - Exit")
                print("  stats - Show stats")
                print("  help - Show this help\n")
                continue
            
            if query_lower == 'stats':
                print(f"\n📊 Collection: {count} chunks")
                print(f"   Model: {rag.config.ollama_model}")
                print(f"   Security: {sum(1 for k, v in vars(rag.config).items() if k.startswith('enable_') and v)} layers active\n")
                continue
            
            # Process query
            result = rag.query(query)
            
            print(f"\nAnswer:\n{result['answer']}\n")
            
            if rag.config.debug and result['metadata'].get('corrections'):
                print(f"[Debug] Applied {len(result['metadata']['corrections'])} corrections")
        
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!\n")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}\n")
            if rag.config.debug:
                import traceback
                traceback.print_exc()


if __name__ == "__main__":
    main()
