# hybrid_agentic_rag.py
"""
Hybrid Agentic RAG System with OpenRouter API
==============================================
- OpenRouter API: Planning, Critique (Mistral 7B Free / Llama 3.1 Free)
- TinyLlama Local: Answer Generation (saves API costs)

Features:
- Intelligent query planning
- Multi-hop retrieval
- Self-reflection & revision loop
- Rate limit handling with model fallback
- Comprehensive output cleanup
- Security guards (PII, injection, toxicity)

Author: Your Name
Date: 2024
"""

# ========================================
# LOAD ENVIRONMENT VARIABLES FIRST!
# ========================================
from dotenv import load_dotenv
load_dotenv()

import os
import re
import json
import time
import requests
from typing import TypedDict, List, Dict, Optional, Any, Literal
from dataclasses import dataclass, field
from datetime import datetime

from langgraph.graph import StateGraph, END
from chromadb import PersistentClient
from embedding.embed_model import get_embedding_model
from security.guards import scan_input, scan_output, contains_pii

# Local LLM
try:
    from langchain_ollama import OllamaLLM
except ImportError:
    from langchain_community.llms import Ollama as OllamaLLM


# ========================================
# CONFIGURATION
# ========================================
@dataclass
class HybridConfig:
    """Configuration for hybrid agentic RAG system"""
    
    # Paths
    base_dir: str = field(default_factory=lambda: os.path.dirname(os.path.abspath(__file__)))
    db_path: str = None
    collection_name: str = "document_collection"
    
    # OpenRouter API Settings
    openrouter_api_key: str = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1/chat/completions"
    openrouter_model: str = "mistralai/mistral-7b-instruct:free"
    openrouter_temperature: float = 0.3
    openrouter_max_tokens: int = 300
    
    # Optional OpenRouter headers
    site_url: str = "http://localhost"
    site_name: str = "HybridAgenticRAG"
    
    # TinyLlama Local Settings
    local_model: str = None
    local_temperature: float = 0.2
    local_num_predict: int = 250
    local_num_ctx: int = 1024
    
    # Retrieval Settings
    top_k: int = 4
    max_context_chars: int = 1200
    min_confidence: float = 0.3
    
    # Agentic Settings
    max_revisions: int = 2
    min_quality_score: float = 0.6
    
    # Timeouts
    api_timeout: int = 30
    
    # Debug
    debug: bool = True
    
    def __post_init__(self):
        # Set db_path
        if self.db_path is None:
            self.db_path = os.path.join(self.base_dir, "db", "chroma_db")
        
        # Load OpenRouter API key from environment
        if self.openrouter_api_key is None:
            self.openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
            if not self.openrouter_api_key:
                raise ValueError(
                    "\n" + "=" * 60 +
                    "\n❌ OPENROUTER_API_KEY not found!\n" +
                    "=" * 60 +
                    "\n\nSetup Instructions:\n"
                    "1. Create a .env file in your project root\n"
                    "2. Add: OPENROUTER_API_KEY=sk-or-v1-your-key-here\n"
                    "3. Get your free key at: https://openrouter.ai/keys\n"
                    + "=" * 60
                )
        
        # Load local model from environment
        if self.local_model is None:
            self.local_model = os.getenv("OLLAMA_MODEL", "tinyllama:latest")


# ========================================
# STATE DEFINITION
# ========================================
class HybridState(TypedDict):
    """State passed between agents in the workflow"""
    
    # Input
    query: str
    sanitized_query: str
    
    # Planning (OpenRouter API)
    query_type: str
    complexity: Literal["simple", "moderate", "complex"]
    sub_queries: List[str]
    plan_reasoning: str
    
    # Retrieval
    chunks: List[Dict[str, Any]]
    context: str
    confidence: float
    
    # Generation (TinyLlama)
    draft_answer: str
    
    # Critique (OpenRouter API + Rules)
    critique: Dict[str, Any]
    quality_score: float
    issues: List[str]
    improvement_suggestions: str
    revision_count: int
    
    # Final
    final_answer: str
    
    # Control
    stop_reason: Optional[str]
    api_calls_made: int
    local_calls_made: int


# ========================================
# OPENROUTER API CLIENT
# ========================================
class OpenRouterClient:
    """
    Client for OpenRouter API with:
    - Rate limit handling
    - Automatic model fallback
    - Usage tracking
    """
    
    # Free models to try (fallback chain)
    FREE_MODELS = [
        "mistralai/mistral-7b-instruct:free",
        "meta-llama/llama-3.1-8b-instruct:free",
        "google/gemma-2-9b-it:free",
        "qwen/qwen-2-7b-instruct:free",
        "microsoft/phi-3-mini-128k-instruct:free",
    ]
    
    def __init__(self, config: HybridConfig):
        self.config = config
        self.base_url = config.openrouter_base_url
        self.api_key = config.openrouter_api_key
        self.current_model_index = 0
        
        # Find initial model in list
        try:
            self.current_model_index = self.FREE_MODELS.index(config.openrouter_model)
        except ValueError:
            self.current_model_index = 0
        
        # Usage tracking
        self.total_requests = 0
        self.total_tokens = 0
        self.errors = 0
        self.rate_limits = 0
        
        # Headers
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": config.site_url,
            "X-Title": config.site_name,
        }
    
    def get_current_model(self) -> str:
        """Get current model"""
        return self.FREE_MODELS[self.current_model_index % len(self.FREE_MODELS)]
    
    def switch_to_next_model(self) -> str:
        """Switch to next free model"""
        self.current_model_index = (self.current_model_index + 1) % len(self.FREE_MODELS)
        new_model = self.get_current_model()
        if self.config.debug:
            print(f"   🔄 Switching to: {new_model}")
        return new_model
    
    def chat(self,
             system_prompt: str,
             user_message: str,
             max_tokens: int = None,
             temperature: float = None,
             retry_count: int = 0) -> tuple:
        """
        Send chat request with retry and model fallback.
        
        Returns:
            Tuple of (response_text, success_bool)
        """
        max_retries = len(self.FREE_MODELS)
        
        if retry_count >= max_retries:
            return "All models rate limited. Try again later.", False
        
        try:
            current_model = self.get_current_model()
            
            payload = {
                "model": current_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ],
                "max_tokens": max_tokens or self.config.openrouter_max_tokens,
                "temperature": temperature or self.config.openrouter_temperature,
            }
            
            response = requests.post(
                self.base_url,
                headers=self.headers,
                data=json.dumps(payload),
                timeout=self.config.api_timeout
            )
            
            self.total_requests += 1
            
            # Handle rate limiting (429)
            if response.status_code == 429:
                self.rate_limits += 1
                self.errors += 1
                if self.config.debug:
                    print(f"   ⚠️ Rate limited on {current_model}")
                
                # Switch to next model and retry
                self.switch_to_next_model()
                time.sleep(0.5)  # Brief pause
                return self.chat(system_prompt, user_message, max_tokens,
                               temperature, retry_count + 1)
            
            # Handle other HTTP errors
            if response.status_code != 200:
                self.errors += 1
                error_msg = f"API error {response.status_code}"
                try:
                    error_data = response.json()
                    if 'error' in error_data:
                        error_msg = error_data['error'].get('message', error_msg)
                except:
                    pass
                return error_msg, False
            
            # Parse successful response
            result = response.json()
            
            if 'choices' in result and len(result['choices']) > 0:
                text = result['choices'][0]['message']['content']
                
                # Track token usage
                if 'usage' in result:
                    self.total_tokens += result['usage'].get('total_tokens', 0)
                
                return text, True
            else:
                return "No response content", False
        
        except requests.exceptions.Timeout:
            self.errors += 1
            if self.config.debug:
                print(f"   ⚠️ Timeout, trying next model")
            self.switch_to_next_model()
            return self.chat(system_prompt, user_message, max_tokens,
                           temperature, retry_count + 1)
        
        except requests.exceptions.RequestException as e:
            self.errors += 1
            return f"Request error: {str(e)}", False
        
        except Exception as e:
            self.errors += 1
            return f"Error: {str(e)}", False
    
    def get_usage_stats(self) -> Dict:
        """Get API usage statistics"""
        return {
            "total_requests": self.total_requests,
            "total_tokens": self.total_tokens,
            "errors": self.errors,
            "rate_limits": self.rate_limits,
            "current_model": self.get_current_model(),
            "estimated_cost_usd": 0.0  # Free tier
        }
    
    @classmethod
    def list_free_models(cls) -> List[str]:
        """List available free models"""
        return cls.FREE_MODELS


# ========================================
# PLANNER AGENT (OpenRouter API)
# ========================================
class OpenRouterPlannerAgent:
    """
    Uses OpenRouter API for intelligent query planning.
    Falls back to rule-based planning if API fails.
    """
    
    SYSTEM_PROMPT = """You are a query analyzer. Analyze questions and output ONLY valid JSON.

IMPORTANT: Output ONLY the JSON object. No explanation, no markdown, no extra text.

Format:
{"query_type": "definition|list|comparison|explanation|factual|procedural", "complexity": "simple|moderate|complex", "sub_queries": ["query1"], "reasoning": "brief reason"}

Rules:
- query_type: What kind of question
- complexity: simple (1 fact), moderate (2-3 facts), complex (multi-step)
- sub_queries: 1-3 search queries
- reasoning: 1 sentence"""

    def __init__(self, config: HybridConfig, client: OpenRouterClient):
        self.config = config
        self.client = client
        
        # Fallback classification patterns
        self.patterns = {
            'definition': r'^(what is|define|who is|what are|what does|what\'s)\b',
            'list': r'\b(list|types of|examples of|kinds of|categories|enumerate)\b',
            'comparison': r'\b(difference|compare|vs|versus|between|contrast)\b',
            'explanation': r'^(how|why|explain|describe|discuss)\b',
            'procedural': r'\b(steps|process|how to|procedure|method)\b',
        }
    
    def fallback_plan(self, query: str) -> Dict:
        """Rule-based fallback planning"""
        query_lower = query.lower().strip()
        
        # Determine query type
        query_type = "factual"
        for qtype, pattern in self.patterns.items():
            if re.search(pattern, query_lower, re.IGNORECASE):
                query_type = qtype
                break
        
        # Simple complexity heuristic
        word_count = len(query.split())
        if word_count > 15 or ' and ' in query_lower:
            complexity = "moderate"
        elif 'compare' in query_lower or 'difference' in query_lower:
            complexity = "complex"
        else:
            complexity = "simple"
        
        return {
            "query_type": query_type,
            "complexity": complexity,
            "sub_queries": [query],
            "reasoning": "Rule-based classification"
        }
    
    def extract_json(self, response: str) -> Optional[Dict]:
        """
        Robust JSON extraction from LLM response.
        Tries multiple methods.
        """
        if not response:
            return None
        
        response = response.strip()
        
        # Method 1: Direct parse
        try:
            return json.loads(response)
        except:
            pass
        
        # Method 2: Extract from code blocks
        code_patterns = [
            r'```json\s*([\s\S]*?)\s*```',
            r'```\s*([\s\S]*?)\s*```',
        ]
        for pattern in code_patterns:
            match = re.search(pattern, response, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(1).strip())
                except:
                    continue
        
        # Method 3: Find JSON object
        json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', response, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except:
                pass
        
        # Method 4: Extract key-value pairs manually
        try:
            query_type_match = re.search(r'"query_type"\s*:\s*"(\w+)"', response)
            complexity_match = re.search(r'"complexity"\s*:\s*"(\w+)"', response)
            
            if query_type_match:
                return {
                    "query_type": query_type_match.group(1),
                    "complexity": complexity_match.group(1) if complexity_match else "simple",
                    "sub_queries": [],
                    "reasoning": "Partial extraction"
                }
        except:
            pass
        
        return None
    
    def __call__(self, state: HybridState) -> HybridState:
        if self.config.debug:
            print("\n🧠 [PLANNER] Analyzing query (OpenRouter API)...")
        
        query = state['sanitized_query']
        
        # Call OpenRouter API
        user_message = f'Analyze: "{query}"'
        response, success = self.client.chat(
            self.SYSTEM_PROMPT,
            user_message,
            max_tokens=150
        )
        
        state['api_calls_made'] = state.get('api_calls_made', 0) + 1
        
        # Try to parse response
        plan = None
        if success:
            plan = self.extract_json(response)
        
        if plan:
            state['query_type'] = plan.get('query_type', 'factual')
            state['complexity'] = plan.get('complexity', 'simple')
            state['sub_queries'] = plan.get('sub_queries', [query])
            state['plan_reasoning'] = plan.get('reasoning', '')
            
            # Ensure sub_queries is not empty
            if not state['sub_queries']:
                state['sub_queries'] = [query]
            
            if self.config.debug:
                print(f"   ✅ Type: {state['query_type']}")
                print(f"   ✅ Complexity: {state['complexity']}")
                if len(state['sub_queries']) > 1:
                    print(f"   ✅ Sub-queries: {len(state['sub_queries'])}")
        else:
            # Fallback to rule-based
            if self.config.debug:
                reason = "API error" if not success else "JSON parse failed"
                print(f"   ⚠️ {reason}, using rule-based fallback")
            
            plan = self.fallback_plan(query)
            state['query_type'] = plan['query_type']
            state['complexity'] = plan['complexity']
            state['sub_queries'] = plan['sub_queries']
            state['plan_reasoning'] = plan['reasoning']
            
            if self.config.debug:
                print(f"   📋 Type: {state['query_type']} (rule-based)")
        
        return state


# ========================================
# MULTI-HOP RETRIEVER (Local)
# ========================================
class MultiHopRetriever:
    """
    Retrieves documents for multiple queries and merges results.
    Uses embeddings only - no LLM calls.
    """
    
    def __init__(self, config: HybridConfig, embedding_model, collection):
        self.config = config
        self.embedding_model = embedding_model
        self.collection = collection
    
    def retrieve_single(self, query: str) -> List[Dict]:
        """Retrieve chunks for a single query"""
        try:
            embedding = self.embedding_model.encode(
                [query], convert_to_numpy=True
            )[0].tolist()
            
            results = self.collection.query(
                query_embeddings=[embedding],
                n_results=self.config.top_k,
                include=["documents", "metadatas", "distances"]
            )
            
            if not results['documents'] or not results['documents'][0]:
                return []
            
            chunks = []
            for doc, meta, dist in zip(
                results['documents'][0],
                results['metadatas'][0],
                results['distances'][0]
            ):
                chunks.append({
                    'text': doc,
                    'metadata': meta,
                    'distance': dist,
                    'source_query': query
                })
            
            return chunks
        
        except Exception as e:
            if self.config.debug:
                print(f"   ⚠️ Retrieval error: {e}")
            return []
    
    def retrieve_multi_hop(self, queries: List[str]) -> tuple:
        """Retrieve for multiple queries and merge/deduplicate"""
        all_chunks = []
        seen = set()
        
        for query in queries:
            chunks = self.retrieve_single(query)
            
            for chunk in chunks:
                # Deduplicate by first 100 chars
                key = hash(chunk['text'][:100])
                if key not in seen:
                    seen.add(key)
                    all_chunks.append(chunk)
        
        # Sort by distance (best first)
        all_chunks.sort(key=lambda x: x['distance'])
        
        # Take top chunks
        top_chunks = all_chunks[:self.config.top_k + 2]
        
        # Calculate confidence
        if top_chunks:
            avg_dist = sum(c['distance'] for c in top_chunks) / len(top_chunks)
            confidence = max(0, min(1, 1 - (avg_dist / 2.0)))
        else:
            confidence = 0.0
        
        return top_chunks, confidence
    
    def __call__(self, state: HybridState) -> HybridState:
        if self.config.debug:
            print("\n🔍 [RETRIEVER] Multi-hop search...")
        
        sub_queries = state['sub_queries']
        
        try:
            chunks, confidence = self.retrieve_multi_hop(sub_queries)
            
            state['chunks'] = chunks
            state['confidence'] = confidence
            
            # Build context (with truncation)
            context_parts = [c['text'] for c in chunks]
            context = "\n\n".join(context_parts)
            
            if len(context) > self.config.max_context_chars:
                context = context[:self.config.max_context_chars] + "..."
            
            state['context'] = context
            
            if self.config.debug:
                print(f"   ✅ Found: {len(chunks)} chunks")
                print(f"   ✅ Confidence: {confidence:.0%}")
                print(f"   ✅ Context: {len(context)} chars")
            
            # Check if we have enough results
            if not chunks:
                state['stop_reason'] = 'no_results'
                state['final_answer'] = "I couldn't find relevant information to answer this question."
            elif confidence < self.config.min_confidence:
                if self.config.debug:
                    print(f"   ⚠️ Low confidence: {confidence:.0%}")
        
        except Exception as e:
            if self.config.debug:
                print(f"   ❌ Error: {e}")
            state['stop_reason'] = 'retrieval_error'
            state['final_answer'] = f"Search error occurred."
            state['chunks'] = []
            state['context'] = ""
            state['confidence'] = 0.0
        
        return state


# ========================================
# GENERATOR AGENT (TinyLlama Local)
# ========================================
class LocalGeneratorAgent:
    """
    Uses TinyLlama locally for answer generation.
    Includes comprehensive output cleanup.
    """
    
    def __init__(self, config: HybridConfig, llm):
        self.config = config
        self.llm = llm
        
        # Query-type specific prompts
        self.templates = {
            'definition': """Context: {context}

Define: {query}

Provide a clear 1-2 sentence definition based on the context:""",
            
            'list': """Context: {context}

Question: {query}

List the main items mentioned in the context (no duplicates, no incomplete points):""",
            
            'comparison': """Context: {context}

Question: {query}

Explain the key differences based on the context:""",
            
            'explanation': """Context: {context}

Question: {query}

Explain clearly and concisely using the context:""",
            
            'procedural': """Context: {context}

Question: {query}

Describe the steps or process based on the context:""",
            
            'factual': """Context: {context}

Question: {query}

Answer based on the context:""",
            
            'default': """Context: {context}

Question: {query}

Answer concisely using only the context provided:"""
        }
        
        # Prefixes to remove
        self.prefixes_to_remove = [
            'answer:', 'response:', 'here is', 'here are', 
            'based on the context', 'according to the context',
            'the answer is', 'sure,', 'certainly,', 'of course,',
            'in summary,', 'to summarize,', 'in conclusion,',
            'the context states', 'the context mentions',
        ]
    
    def build_prompt(self, query: str, context: str, query_type: str,
                     suggestions: str = None) -> str:
        """Build the prompt for TinyLlama"""
        template = self.templates.get(query_type, self.templates['default'])
        prompt = template.format(context=context, query=query)
        
        # Add revision suggestions if this is a retry
        if suggestions:
            prompt += f"\n\n(Improvements needed: {suggestions})"
        
        return prompt
    
    def remove_duplicate_points(self, text: str) -> str:
        """Remove duplicate numbered points from list output"""
        lines = text.split('\n')
        seen_content = set()
        unique_lines = []
        point_number = 0
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Check if it's a numbered point
            match = re.match(r'^(\d+)[\.\)]\s*(.+)$', line)
            if match:
                content = match.group(2).strip()
                # Normalize for comparison (first 40 chars, lowercase)
                content_normalized = re.sub(r'[^\w\s]', '', content.lower())[:40]
                
                if content_normalized not in seen_content:
                    seen_content.add(content_normalized)
                    point_number += 1
                    unique_lines.append(f"{point_number}. {content}")
            else:
                # Non-numbered line, keep as is
                unique_lines.append(line)
        
        return '\n\n'.join(unique_lines)
    
    def cleanup(self, answer: str, query_type: str = None) -> str:
        """
        Comprehensive cleanup for TinyLlama output.
        """
        if not answer:
            return ""
        
        answer = answer.strip()
        
        # Step 1: Remove common prefixes
        answer_lower = answer.lower()
        for prefix in self.prefixes_to_remove:
            if answer_lower.startswith(prefix):
                answer = answer[len(prefix):].strip()
                answer = answer.lstrip(':,.- ')
                answer_lower = answer.lower()
        
        # Step 2: Remove duplicate numbered points
        if query_type == 'list' or re.search(r'^\d+[\.\)]', answer, re.MULTILINE):
            answer = self.remove_duplicate_points(answer)
        
        # Step 3: Remove incomplete final point (e.g., "5." or "5. ")
        answer = re.sub(r'\n\d+[\.\)]\s*$', '', answer)
        answer = re.sub(r'\n\d+\s*$', '', answer)
        
        # Step 4: Handle incomplete sentences
        answer = answer.strip()
        if answer and answer[-1] not in '.!?':
            # Find last complete sentence
            last_punct = max(
                answer.rfind('.'),
                answer.rfind('!'),
                answer.rfind('?')
            )
            
            # Keep if we have at least half the text
            if last_punct > len(answer) * 0.5:
                answer = answer[:last_punct + 1]
            elif last_punct > 30:
                answer = answer[:last_punct + 1]
            else:
                # Add period if answer is reasonable length
                if len(answer) > 20:
                    answer += '.'
        
        # Step 5: Clean up whitespace
        answer = re.sub(r'\n{3,}', '\n\n', answer)
        answer = re.sub(r' {2,}', ' ', answer)
        
        # Step 6: Remove any remaining prompt artifacts
        patterns_to_remove = [
            r'^\s*Context:.*?\n',
            r'^\s*Question:.*?\n',
            r'\n\s*Note:.*$',
            r'\n\s*Important:.*$',
        ]
        for pattern in patterns_to_remove:
            answer = re.sub(pattern, '', answer, flags=re.IGNORECASE | re.DOTALL)
        
        return answer.strip()
    
    def __call__(self, state: HybridState) -> HybridState:
        revision = state.get('revision_count', 0)
        
        if self.config.debug:
            status = f"(revision {revision})" if revision > 0 else ""
            print(f"\n🤖 [GENERATOR] TinyLlama generating {status}...")
        
        # Get improvement suggestions if revising
        suggestions = None
        if revision > 0:
            suggestions = state.get('improvement_suggestions', '')
        
        # Build prompt
        prompt = self.build_prompt(
            state['sanitized_query'],
            state['context'],
            state['query_type'],
            suggestions
        )
        
        try:
            response = self.llm.invoke(prompt)
            answer = self.cleanup(response, state['query_type'])
            
            state['draft_answer'] = answer
            state['local_calls_made'] = state.get('local_calls_made', 0) + 1
            
            if self.config.debug:
                print(f"   ✅ Generated: {len(answer)} chars")
        
        except Exception as e:
            if self.config.debug:
                print(f"   ❌ Error: {e}")
            state['draft_answer'] = ""
            state['stop_reason'] = 'generation_error'
            state['final_answer'] = "I couldn't generate an answer."
        
        return state


# ========================================
# CRITIC AGENT (OpenRouter API + Rules)
# ========================================
class OpenRouterCriticAgent:
    """
    Evaluates answer quality using:
    1. Rule-based checks (always runs)
    2. OpenRouter API (if available)
    
    Combines both for robust evaluation.
    """
    
    SYSTEM_PROMPT = """Evaluate this answer. Output ONLY valid JSON.

{"score": 0.0-1.0, "issues": ["issue1"], "improvements": "suggestion"}

Score: 0.9+=excellent, 0.7-0.9=good, 0.5-0.7=needs work, <0.5=poor
Check: accuracy, completeness, grounding, no repetition."""

    def __init__(self, config: HybridConfig, client: OpenRouterClient):
        self.config = config
        self.client = client
        
        # Stopwords for overlap calculation
        self.stopwords = {
            'the', 'a', 'an', 'is', 'are', 'was', 'were', 'and', 'or', 'but',
            'in', 'on', 'at', 'to', 'for', 'of', 'with', 'this', 'that', 'be',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
            'should', 'can', 'may', 'might', 'must', 'it', 'its', 'as', 'by',
            'from', 'they', 'them', 'their', 'we', 'our', 'you', 'your', 'he',
            'she', 'him', 'her', 'which', 'who', 'what', 'when', 'where', 'how',
            'why', 'all', 'each', 'every', 'both', 'few', 'more', 'most', 'some',
            'such', 'no', 'not', 'only', 'same', 'so', 'than', 'too', 'very',
            'just', 'also', 'now', 'here', 'there', 'then', 'if', 'about',
        }
    
    def rule_based_critique(self, query: str, context: str, answer: str) -> Dict:
        """
        Comprehensive rule-based evaluation.
        Returns score and issues.
        """
        issues = []
        score = 1.0
        
        if not answer:
            return {
                "score": 0.0,
                "issues": ["Empty answer"],
                "improvements": "Generate actual content"
            }
        
        # ===== Check 1: Length =====
        word_count = len(answer.split())
        if word_count < 8:
            issues.append("Too short")
            score -= 0.3
        elif word_count > 400:
            issues.append("Too long")
            score -= 0.1
        
        # ===== Check 2: Completeness =====
        # Incomplete numbered point
        if re.search(r'\n\d+[\.\)]\s*$', answer):
            issues.append("Incomplete numbered point")
            score -= 0.25
        
        # Missing ending punctuation
        if answer.strip() and answer.strip()[-1] not in '.!?':
            issues.append("Incomplete ending")
            score -= 0.15
        
        # ===== Check 3: Duplicate Content =====
        lines = [l.strip() for l in answer.split('\n') if l.strip()]
        if len(lines) > 2:
            contents = []
            for line in lines:
                match = re.match(r'^\d+[\.\)]\s*(.+)$', line)
                content = match.group(1).lower()[:35] if match else line.lower()[:35]
                contents.append(content)
            
            unique_contents = set(contents)
            duplicates = len(contents) - len(unique_contents)
            if duplicates > 0:
                issues.append(f"{duplicates} duplicate point(s)")
                score -= 0.2 * duplicates
        
        # ===== Check 4: Context Grounding =====
        answer_words = set(answer.lower().split()) - self.stopwords
        context_words = set(context.lower().split()) - self.stopwords
        
        overlap = 0.5
        if answer_words and context_words:
            overlap = len(answer_words & context_words) / len(answer_words)
            if overlap < 0.2:
                issues.append("Poorly grounded in context")
                score -= 0.3
            elif overlap < 0.35:
                issues.append("Could be better grounded")
                score -= 0.15
        
        # ===== Check 5: Query Relevance =====
        query_words = set(query.lower().split()) - self.stopwords
        if query_words and answer_words:
            query_coverage = len(query_words & answer_words) / len(query_words)
            if query_coverage < 0.15:
                issues.append("May not address the question")
                score -= 0.2
        
        # ===== Check 6: Repetitive Phrasing =====
        sentences = [s.strip() for s in re.split(r'[.!?]+', answer) if len(s.strip()) > 15]
        if len(sentences) > 2:
            starts = [s[:25].lower() for s in sentences]
            unique_starts = set(starts)
            if len(unique_starts) < len(starts) * 0.6:
                issues.append("Repetitive phrasing")
                score -= 0.15
        
        # Clamp score
        score = max(0.0, min(1.0, score))
        
        # Generate improvement suggestions
        improvements = []
        if "duplicate" in str(issues).lower():
            improvements.append("Remove duplicate points")
        if "incomplete" in str(issues).lower():
            improvements.append("Complete all sentences and points")
        if "grounded" in str(issues).lower():
            improvements.append("Use more specific information from context")
        if "short" in str(issues).lower():
            improvements.append("Provide more detail")
        if "question" in str(issues).lower():
            improvements.append("Address the question more directly")
        
        return {
            "score": round(score, 2),
            "issues": issues,
            "improvements": "; ".join(improvements) if improvements else "None needed"
        }
    
    def extract_json(self, response: str) -> Optional[Dict]:
        """Extract JSON from API response"""
        if not response:
            return None
        
        try:
            return json.loads(response.strip())
        except:
            pass
        
        patterns = [
            r'```json\s*([\s\S]*?)\s*```',
            r'```\s*([\s\S]*?)\s*```',
            r'\{[\s\S]*?\}'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, response)
            if match:
                try:
                    json_str = match.group(1) if '```' in pattern else match.group(0)
                    return json.loads(json_str.strip())
                except:
                    continue
        
        return None
    
    def __call__(self, state: HybridState) -> HybridState:
        if self.config.debug:
            print("\n🔎 [CRITIC] Evaluating answer...")
        
        query = state['sanitized_query']
        context = state['context']
        answer = state['draft_answer']
        revision_count = state.get('revision_count', 0)
        
        # Always run rule-based evaluation first
        rule_critique = self.rule_based_critique(query, context, answer)
        
        # Try API for additional evaluation
        api_critique = None
        eval_request = f'''Question: "{query}"
Context (truncated): {context[:350]}...
Answer: {answer}'''
        
        response, success = self.client.chat(
            self.SYSTEM_PROMPT,
            eval_request,
            max_tokens=120
        )
        
        state['api_calls_made'] = state.get('api_calls_made', 0) + 1
        
        if success:
            api_critique = self.extract_json(response)
        
        # Combine critiques
        if api_critique and 'score' in api_critique:
            # Take the stricter (lower) score
            final_score = min(rule_critique['score'], float(api_critique.get('score', 1.0)))
            
            # Combine issues
            all_issues = list(set(
                rule_critique['issues'] + 
                api_critique.get('issues', [])
            ))
            
            improvements = api_critique.get('improvements', rule_critique['improvements'])
            
            if self.config.debug:
                print(f"   📊 Score: {final_score:.0%} (rule: {rule_critique['score']:.0%}, API: {api_critique.get('score', 'N/A')})")
        else:
            # Use rule-based only
            final_score = rule_critique['score']
            all_issues = rule_critique['issues']
            improvements = rule_critique['improvements']
            
            if self.config.debug:
                print(f"   📊 Score: {final_score:.0%} (rule-based)")
        
        # Update state
        state['critique'] = {
            'score': final_score,
            'issues': all_issues,
            'improvements': improvements
        }
        state['quality_score'] = final_score
        state['issues'] = all_issues
        state['improvement_suggestions'] = improvements
        
        if self.config.debug and all_issues:
            print(f"   ⚠️ Issues: {all_issues}")
        
        # Decision: revise or accept
        if (final_score < self.config.min_quality_score and 
            revision_count < self.config.max_revisions):
            state['revision_count'] = revision_count + 1
            if self.config.debug:
                print(f"   🔄 Revision needed ({revision_count + 1}/{self.config.max_revisions})")
        else:
            state['final_answer'] = answer
            if self.config.debug:
                if final_score >= self.config.min_quality_score:
                    print(f"   ✅ Accepted (quality: {final_score:.0%})")
                else:
                    print(f"   ✅ Accepted (max revisions reached)")
        
        return state


# ========================================
# SECURITY GUARD
# ========================================
class SecurityGuard:
    """
    Input and output security checks.
    Uses LLM-Guard and PII detection.
    """
    
    def __init__(self, config: HybridConfig):
        self.config = config
    
    def check_input(self, state: HybridState) -> HybridState:
        if self.config.debug:
            print("\n🛡️ [SECURITY] Input check...")
        
        query = state['query']
        
        try:
            is_safe, sanitized, metadata = scan_input(query)
            state['sanitized_query'] = sanitized
            
            if not is_safe:
                state['stop_reason'] = 'input_blocked'
                
                # Determine specific message
                issues = metadata.get('issues', [])
                if 'pii_request' in issues:
                    state['final_answer'] = "I cannot provide personally identifiable information."
                elif 'prompt_injection' in issues:
                    state['final_answer'] = "I cannot process this type of request."
                else:
                    state['final_answer'] = "I cannot process this request for security reasons."
                
                if self.config.debug:
                    print(f"   ❌ Blocked: {issues}")
            else:
                if self.config.debug:
                    print("   ✅ Safe")
        
        except Exception as e:
            # On error, allow query through but log warning
            state['sanitized_query'] = query
            if self.config.debug:
                print(f"   ⚠️ Guard error (allowing): {e}")
        
        return state
    
    def check_output(self, state: HybridState) -> HybridState:
        if self.config.debug:
            print("\n🛡️ [SECURITY] Output check...")
        
        answer = state.get('final_answer', '')
        
        if not answer:
            return state
        
        try:
            # Check for PII in output
            has_pii, entities = contains_pii(answer)
            
            if has_pii:
                if self.config.debug:
                    print(f"   ❌ PII detected: {entities}")
                state['final_answer'] = "I cannot provide this information as it may contain personal data."
                state['stop_reason'] = 'pii_in_output'
            else:
                if self.config.debug:
                    print("   ✅ Safe")
        
        except Exception as e:
            if self.config.debug:
                print(f"   ⚠️ Guard error (allowing): {e}")
        
        return state


# ========================================
# ROUTING FUNCTIONS
# ========================================
def route_after_input_guard(state: HybridState) -> str:
    """Route after input security check"""
    if state.get('stop_reason'):
        return "end"
    return "planner"


def route_after_retriever(state: HybridState) -> str:
    """Route after retrieval"""
    if state.get('stop_reason') or not state.get('chunks'):
        return "end"
    return "generator"


def route_after_critic(state: HybridState) -> str:
    """Route after critic evaluation - key agentic decision point"""
    if not state.get('final_answer'):
        # No final answer means revision needed
        return "generator"
    return "output_guard"


# ========================================
# MAIN HYBRID AGENTIC RAG SYSTEM
# ========================================
class HybridAgenticRAG:
    """
    Hybrid Agentic RAG System
    ==========================
    
    Architecture:
    - OpenRouter API (Free): Planning, Critique
    - TinyLlama (Local): Answer Generation
    
    Features:
    - Intelligent query planning
    - Multi-hop retrieval
    - Self-reflection & revision loop
    - Rate limit handling with model fallback
    - Comprehensive security guards
    
    Cost: FREE (using free tier API models)
    """
    
    def __init__(self, config_dict: Dict = None):
        """
        Initialize the Hybrid Agentic RAG system.
        
        Args:
            config_dict: Optional configuration overrides
        """
        # Load configuration
        if config_dict:
            self.config = HybridConfig(**config_dict)
        else:
            self.config = HybridConfig()
        
        print("=" * 60)
        print("🚀 HYBRID AGENTIC RAG SYSTEM")
        print("=" * 60)
        print(f"🌐 API: OpenRouter ({self.config.openrouter_model})")
        print(f"💻 Local: {self.config.local_model}")
        print("=" * 60)
        
        # Initialize OpenRouter client
        print("\n🔄 Connecting to OpenRouter API...")
        self.openrouter = OpenRouterClient(self.config)
        
        # Initialize local LLM
        print("🔄 Loading local LLM...")
        self.local_llm = OllamaLLM(
            model=self.config.local_model,
            temperature=self.config.local_temperature,
            num_predict=self.config.local_num_predict,
            num_ctx=self.config.local_num_ctx
        )
        
        # Initialize ChromaDB
        print("🔄 Connecting to ChromaDB...")
        self.client = PersistentClient(path=self.config.db_path)
        self.collection = self.client.get_or_create_collection(
            name=self.config.collection_name
        )
        
        # Initialize embedding model
        print("🔄 Loading embedding model...")
        self.embedding_model = get_embedding_model()
        
        # Initialize agents
        print("🔄 Initializing agents...")
        self.security = SecurityGuard(self.config)
        self.planner = OpenRouterPlannerAgent(self.config, self.openrouter)
        self.retriever = MultiHopRetriever(
            self.config, self.embedding_model, self.collection
        )
        self.generator = LocalGeneratorAgent(self.config, self.local_llm)
        self.critic = OpenRouterCriticAgent(self.config, self.openrouter)
        
        # Build workflow graph
        self.graph = self._build_graph()
        
        print("\n" + "=" * 60)
        print("✅ System Ready!")
        print(f"📚 Documents: {self.collection.count()} chunks")
        print(f"🔄 Max revisions: {self.config.max_revisions}")
        print(f"📊 Quality threshold: {self.config.min_quality_score:.0%}")
        print("=" * 60 + "\n")
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow"""
        workflow = StateGraph(HybridState)
        
        # Add nodes
        workflow.add_node("input_guard", self.security.check_input)
        workflow.add_node("planner", self.planner)
        workflow.add_node("retriever", self.retriever)
        workflow.add_node("generator", self.generator)
        workflow.add_node("critic", self.critic)
        workflow.add_node("output_guard", self.security.check_output)
        
        # Set entry point
        workflow.set_entry_point("input_guard")
        
        # Add edges
        workflow.add_conditional_edges(
            "input_guard",
            route_after_input_guard,
            {"planner": "planner", "end": END}
        )
        
        workflow.add_edge("planner", "retriever")
        
        workflow.add_conditional_edges(
            "retriever",
            route_after_retriever,
            {"generator": "generator", "end": END}
        )
        
        workflow.add_edge("generator", "critic")
        
        # Revision loop
        workflow.add_conditional_edges(
            "critic",
            route_after_critic,
            {"generator": "generator", "output_guard": "output_guard"}
        )
        
        workflow.add_edge("output_guard", END)
        
        # Compile
        return workflow.compile()
    
    def query(self, query: str) -> Dict[str, Any]:
        """
        Process a query through the hybrid agentic pipeline.
        
        Args:
            query: User's question
            
        Returns:
            Dictionary with answer and metadata
        """
        # Initialize state
        initial_state: HybridState = {
            'query': query,
            'sanitized_query': '',
            'query_type': 'factual',
            'complexity': 'simple',
            'sub_queries': [],
            'plan_reasoning': '',
            'chunks': [],
            'context': '',
            'confidence': 0.0,
            'draft_answer': '',
            'critique': {},
            'quality_score': 0.0,
            'issues': [],
            'improvement_suggestions': '',
            'revision_count': 0,
            'final_answer': '',
            'stop_reason': None,
            'api_calls_made': 0,
            'local_calls_made': 0,
        }
        
        # Run workflow
        final_state = self.graph.invoke(initial_state)
        
        # Return results
        return {
            'answer': final_state.get('final_answer', ''),
            'metadata': {
                'query_type': final_state.get('query_type'),
                'complexity': final_state.get('complexity'),
                'confidence': final_state.get('confidence', 0),
                'quality_score': final_state.get('quality_score', 0),
                'revisions': final_state.get('revision_count', 0),
                'api_calls': final_state.get('api_calls_made', 0),
                'local_calls': final_state.get('local_calls_made', 0),
                'chunks_used': len(final_state.get('chunks', [])),
                'sub_queries': final_state.get('sub_queries', []),
                'issues': final_state.get('issues', []),
                'stop_reason': final_state.get('stop_reason'),
            }
        }
    
    def get_stats(self) -> Dict:
        """Get system usage statistics"""
        return {
            "openrouter": self.openrouter.get_usage_stats(),
            "collection_size": self.collection.count(),
            "config": {
                "max_revisions": self.config.max_revisions,
                "min_quality_score": self.config.min_quality_score,
                "local_model": self.config.local_model,
            }
        }


# ========================================
# CLI INTERFACE
# ========================================
def print_banner():
    """Print welcome banner"""
    print("\n" + "=" * 60)
    print("🤖 HYBRID AGENTIC RAG")
    print("   OpenRouter API (Planning/Critique) + TinyLlama (Generation)")
    print("=" * 60)
    print("\nCommands:")
    print("  • Type your question and press Enter")
    print("  • 'quit' / 'exit' / 'q' - Exit the program")
    print("  • 'stats' - Show usage statistics")
    print("  • 'models' - List available free API models")
    print("  • 'help' - Show this help message")
    print("-" * 60)


def main():
    """Main CLI interface"""
    
    # Check for API key
    if not os.getenv("OPENROUTER_API_KEY"):
        print("\n" + "=" * 60)
        print("⚠️  OPENROUTER_API_KEY not found!")
        print("=" * 60)
        print("\n📝 Setup Instructions:")
        print("\n1. Get your free API key:")
        print("   → https://openrouter.ai/keys")
        print("\n2. Create a .env file in your project root:")
        print("   OPENROUTER_API_KEY=sk-or-v1-your-key-here")
        print("\n3. Or set environment variable:")
        print("   Linux/Mac: export OPENROUTER_API_KEY='your-key'")
        print("   Windows:   set OPENROUTER_API_KEY=your-key")
        print("\n" + "=" * 60)
        return
    
    # Initialize system
    try:
        rag = HybridAgenticRAG()
    except Exception as e:
        print(f"\n❌ Initialization Error: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print_banner()
    
    # Main loop
    while True:
        try:
            query = input("\n❓ Question: ").strip()
            
            if not query:
                continue
            
            query_lower = query.lower()
            
            # Handle commands
            if query_lower in ('quit', 'exit', 'q'):
                stats = rag.get_stats()
                print(f"\n📊 Session Statistics:")
                print(f"   API Requests: {stats['openrouter']['total_requests']}")
                print(f"   Total Tokens: {stats['openrouter']['total_tokens']}")
                print(f"   Rate Limits Hit: {stats['openrouter']['rate_limits']}")
                print(f"   Current Model: {stats['openrouter']['current_model']}")
                print(f"   Errors: {stats['openrouter']['errors']}")
                print("\n👋 Goodbye!\n")
                break
            
            if query_lower == 'stats':
                stats = rag.get_stats()
                print(f"\n📊 Statistics:")
                print(f"   Collection: {stats['collection_size']} chunks")
                print(f"   API Requests: {stats['openrouter']['total_requests']}")
                print(f"   Tokens Used: {stats['openrouter']['total_tokens']}")
                print(f"   Current Model: {stats['openrouter']['current_model']}")
                print(f"   Rate Limits: {stats['openrouter']['rate_limits']}")
                print(f"   Errors: {stats['openrouter']['errors']}")
                continue
            
            if query_lower == 'models':
                print("\n🆓 Available FREE models on OpenRouter:")
                for model in OpenRouterClient.list_free_models():
                    marker = "→" if model == rag.openrouter.get_current_model() else " "
                    print(f"   {marker} {model}")
                continue
            
            if query_lower == 'help':
                print_banner()
                continue
            
            # Process query
            start_time = time.time()
            result = rag.query(query)
            elapsed = time.time() - start_time
            
            # Display answer
            print(f"\n{'─' * 60}")
            print(f"📌 Answer:\n")
            print(result['answer'])
            print(f"\n{'─' * 60}")
            
            # Display metadata
            meta = result['metadata']
            print(f"\n📊 Query Info:")
            print(f"   Type: {meta['query_type']} | Complexity: {meta['complexity']}")
            print(f"   Confidence: {meta['confidence']:.0%} | Quality: {meta['quality_score']:.0%}")
            print(f"   Chunks: {meta['chunks_used']} | Revisions: {meta['revisions']}")
            print(f"   API Calls: {meta['api_calls']} | Local Calls: {meta['local_calls']}")
            print(f"   Time: {elapsed:.2f}s")
            
            if len(meta.get('sub_queries', [])) > 1:
                print(f"   Sub-queries: {len(meta['sub_queries'])}")
            
            if meta.get('issues'):
                print(f"   Issues: {meta['issues']}")
            
            if meta.get('stop_reason') and meta['stop_reason'] != 'None':
                print(f"   Stop Reason: {meta['stop_reason']}")
        
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!\n")
            break
        
        except Exception as e:
            print(f"\n❌ Error: {e}")
            if rag.config.debug:
                import traceback
                traceback.print_exc()


# ========================================
# ENTRY POINT
# ========================================
if __name__ == "__main__":
    main()