#!/usr/bin/env python3
"""
Enhanced Reranking Module.

This module provides advanced reranking capabilities with multiple strategies,
context-aware reranking, and optimized performance for the RAG pipeline.
"""

import sys
import os
import time
import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import numpy as np
from pathlib import Path

# Add RAG pipeline to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'RAG-Pipeline', 'src'))

try:
    from sentence_transformers import CrossEncoder
    from sklearn.metrics.pairwise import cosine_similarity
    import torch
except ImportError as e:
    logging.warning(f"Some dependencies not available: {e}")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class RerankResult:
    """Result from reranking operation."""
    text: str
    score: float
    rank: int
    metadata: Dict[str, Any]
    rerank_strategy: str
    confidence: float
    context_relevance: float

class ContextualReranker:
    """Context-aware reranking using multiple strategies."""
    
    def __init__(self, config: Dict[str, Any] = None):
        """Initialize the contextual reranker."""
        self.config = config or {}
        self.enabled = self.config.get('enabled', True)
        
        if not self.enabled:
            logger.info("Contextual reranking is disabled")
            return
        
        # Reranking parameters
        self.top_k_before_rerank = self.config.get('top_k_before_rerank', 20)
        self.top_k_after_rerank = self.config.get('top_k_after_rerank', 5)
        self.score_threshold = self.config.get('score_threshold', 0.1)
        self.normalize_scores = self.config.get('normalize_scores', True)
        
        # Strategy weights
        self.strategy_weights = self.config.get('strategy_weights', {
            'cross_encoder': 0.4,
            'semantic_similarity': 0.3,
            'keyword_overlap': 0.2,
            'context_relevance': 0.1
        })
        
        # Initialize models
        self.cross_encoder = None
        self._load_models()
        
        logger.info("🚀 Contextual reranker initialized")
    
    def _load_models(self):
        """Load reranking models."""
        try:
            model_name = self.config.get('model_name', 'cross-encoder/ms-marco-MiniLM-L-6-v2')
            model_path = self.config.get('model_path', 'models/reranking/')
            
            # Load cross-encoder model
            if os.path.exists(model_path):
                self.cross_encoder = CrossEncoder(model_path)
            else:
                self.cross_encoder = CrossEncoder(model_name)
                # Save model for future use
                os.makedirs(model_path, exist_ok=True)
                self.cross_encoder.save(model_path)
            
            logger.info(f"✅ Cross-encoder model loaded: {model_name}")
            
        except Exception as e:
            logger.warning(f"⚠️ Could not load cross-encoder model: {e}")
            self.cross_encoder = None
    
    def rerank_with_context(
        self, 
        query: str, 
        results: List[Any], 
        context: Dict[str, Any] = None
    ) -> List[RerankResult]:
        """Rerank results using multiple strategies with context awareness."""
        
        if not self.enabled or not results:
            return self._convert_to_rerank_results(results)
        
        logger.info(f"🔄 Reranking {len(results)} results with context")
        
        # Limit results for reranking
        candidates = results[:self.top_k_before_rerank]
        
        # Apply multiple reranking strategies
        reranked_results = []
        
        for i, result in enumerate(candidates):
            # Get result text and metadata
            text = getattr(result, 'text', str(result))
            metadata = getattr(result, 'metadata', {})
            original_score = getattr(result, 'score', getattr(result, 'combined_score', 0.0))
            
            # Calculate scores for each strategy
            scores = {}
            
            # Cross-encoder score
            if self.cross_encoder:
                scores['cross_encoder'] = self._calculate_cross_encoder_score(query, text)
            
            # Semantic similarity score
            scores['semantic_similarity'] = self._calculate_semantic_similarity(query, text)
            
            # Keyword overlap score
            scores['keyword_overlap'] = self._calculate_keyword_overlap(query, text)
            
            # Context relevance score
            scores['context_relevance'] = self._calculate_context_relevance(query, text, context)
            
            # Calculate weighted combined score
            combined_score = self._calculate_weighted_score(scores)
            
            # Create rerank result
            rerank_result = RerankResult(
                text=text,
                score=combined_score,
                rank=i + 1,
                metadata=metadata,
                rerank_strategy='multi_strategy',
                confidence=self._calculate_confidence(scores),
                context_relevance=scores.get('context_relevance', 0.0)
            )
            
            reranked_results.append(rerank_result)
        
        # Sort by combined score
        reranked_results.sort(key=lambda x: x.score, reverse=True)
        
        # Apply score threshold
        filtered_results = [
            result for result in reranked_results 
            if result.score >= self.score_threshold
        ]
        
        # Limit to top-k
        final_results = filtered_results[:self.top_k_after_rerank]
        
        # Update ranks
        for i, result in enumerate(final_results):
            result.rank = i + 1
        
        logger.info(f"✅ Reranking completed: {len(final_results)} results")
        return final_results
    
    def _calculate_cross_encoder_score(self, query: str, text: str) -> float:
        """Calculate cross-encoder score."""
        try:
            if self.cross_encoder:
                score = self.cross_encoder.predict([query, text])
                return float(score)
        except Exception as e:
            logger.warning(f"⚠️ Cross-encoder scoring failed: {e}")
        
        return 0.0
    
    def _calculate_semantic_similarity(self, query: str, text: str) -> float:
        """Calculate semantic similarity score."""
        try:
            # Simple word overlap as fallback
            query_words = set(query.lower().split())
            text_words = set(text.lower().split())
            
            if not query_words or not text_words:
                return 0.0
            
            intersection = query_words.intersection(text_words)
            union = query_words.union(text_words)
            
            return len(intersection) / len(union) if union else 0.0
            
        except Exception as e:
            logger.warning(f"⚠️ Semantic similarity calculation failed: {e}")
            return 0.0
    
    def _calculate_keyword_overlap(self, query: str, text: str) -> float:
        """Calculate keyword overlap score."""
        try:
            # Extract key terms from query
            query_terms = [term.lower() for term in query.split() if len(term) > 3]
            text_lower = text.lower()
            
            if not query_terms:
                return 0.0
            
            # Count keyword matches
            matches = sum(1 for term in query_terms if term in text_lower)
            
            return matches / len(query_terms) if query_terms else 0.0
            
        except Exception as e:
            logger.warning(f"⚠️ Keyword overlap calculation failed: {e}")
            return 0.0
    
    def _calculate_context_relevance(self, query: str, text: str, context: Dict[str, Any] = None) -> float:
        """Calculate context relevance score."""
        if not context:
            return 0.5  # Neutral score when no context
        
        try:
            relevance_score = 0.5  # Base score
            
            # Document type relevance
            if context.get('document_type'):
                doc_type = context['document_type'].lower()
                if doc_type in text.lower():
                    relevance_score += 0.2
            
            # Topic relevance
            if context.get('topic'):
                topic = context['topic'].lower()
                if topic in text.lower():
                    relevance_score += 0.2
            
            # Domain relevance
            if context.get('domain'):
                domain = context['domain'].lower()
                domain_terms = {
                    'medical': ['treatment', 'healing', 'medical', 'health'],
                    'agricultural': ['farming', 'crop', 'soil', 'agriculture'],
                    'survival': ['survival', 'emergency', 'disaster', 'prep'],
                    'food_storage': ['food', 'storage', 'preserve', 'canning']
                }
                
                if domain in domain_terms:
                    domain_words = domain_terms[domain]
                    matches = sum(1 for word in domain_words if word in text.lower())
                    relevance_score += (matches / len(domain_words)) * 0.1
            
            return min(relevance_score, 1.0)
            
        except Exception as e:
            logger.warning(f"⚠️ Context relevance calculation failed: {e}")
            return 0.5
    
    def _calculate_weighted_score(self, scores: Dict[str, float]) -> float:
        """Calculate weighted combined score."""
        try:
            weighted_sum = 0.0
            total_weight = 0.0
            
            for strategy, score in scores.items():
                weight = self.strategy_weights.get(strategy, 0.0)
                weighted_sum += score * weight
                total_weight += weight
            
            if total_weight > 0:
                return weighted_sum / total_weight
            else:
                return 0.0
                
        except Exception as e:
            logger.warning(f"⚠️ Weighted score calculation failed: {e}")
            return 0.0
    
    def _calculate_confidence(self, scores: Dict[str, float]) -> float:
        """Calculate confidence in the reranking result."""
        try:
            if not scores:
                return 0.0
            
            # Calculate variance of scores as confidence measure
            score_values = list(scores.values())
            mean_score = np.mean(score_values)
            variance = np.var(score_values)
            
            # Higher variance = lower confidence
            confidence = max(0.0, 1.0 - variance)
            
            return confidence
            
        except Exception as e:
            logger.warning(f"⚠️ Confidence calculation failed: {e}")
            return 0.5
    
    def _convert_to_rerank_results(self, results: List[Any]) -> List[RerankResult]:
        """Convert search results to rerank results."""
        rerank_results = []
        
        for i, result in enumerate(results):
            text = getattr(result, 'text', str(result))
            score = getattr(result, 'score', getattr(result, 'combined_score', 0.0))
            metadata = getattr(result, 'metadata', {})
            
            rerank_result = RerankResult(
                text=text,
                score=score,
                rank=i + 1,
                metadata=metadata,
                rerank_strategy='none',
                confidence=1.0,
                context_relevance=0.5
            )
            
            rerank_results.append(rerank_result)
        
        return rerank_results
    
    def get_stats(self) -> Dict[str, Any]:
        """Get reranking statistics."""
        return {
            'enabled': self.enabled,
            'top_k_before_rerank': self.top_k_before_rerank,
            'top_k_after_rerank': self.top_k_after_rerank,
            'score_threshold': self.score_threshold,
            'strategy_weights': self.strategy_weights,
            'cross_encoder_loaded': self.cross_encoder is not None
        }

class MultiStageReranker:
    """Multi-stage reranking pipeline."""
    
    def __init__(self, config: Dict[str, Any] = None):
        """Initialize the multi-stage reranker."""
        self.config = config or {}
        self.stages = []
        
        # Initialize stages
        self._initialize_stages()
        
        logger.info(f"🚀 Multi-stage reranker initialized with {len(self.stages)} stages")
    
    def _initialize_stages(self):
        """Initialize reranking stages."""
        stage_configs = self.config.get('stages', [
            {'type': 'contextual', 'enabled': True},
            {'type': 'semantic', 'enabled': True},
            {'type': 'final', 'enabled': True}
        ])
        
        for stage_config in stage_configs:
            if stage_config.get('enabled', True):
                stage = self._create_stage(stage_config)
                if stage:
                    self.stages.append(stage)
    
    def _create_stage(self, stage_config: Dict[str, Any]):
        """Create a reranking stage."""
        stage_type = stage_config.get('type')
        
        if stage_type == 'contextual':
            return ContextualReranker(stage_config)
        elif stage_type == 'semantic':
            return SemanticReranker(stage_config)
        elif stage_type == 'final':
            return FinalReranker(stage_config)
        else:
            logger.warning(f"⚠️ Unknown stage type: {stage_type}")
            return None
    
    def rerank(self, query: str, results: List[Any], context: Dict[str, Any] = None) -> List[RerankResult]:
        """Apply multi-stage reranking."""
        if not self.stages:
            logger.warning("⚠️ No reranking stages configured")
            return self._convert_to_rerank_results(results)
        
        current_results = results
        
        for i, stage in enumerate(self.stages):
            logger.info(f"🔄 Applying stage {i+1}/{len(self.stages)}: {stage.__class__.__name__}")
            
            if hasattr(stage, 'rerank_with_context'):
                current_results = stage.rerank_with_context(query, current_results, context)
            elif hasattr(stage, 'rerank'):
                current_results = stage.rerank(query, current_results)
            else:
                logger.warning(f"⚠️ Stage {stage.__class__.__name__} has no rerank method")
        
        return current_results
    
    def _convert_to_rerank_results(self, results: List[Any]) -> List[RerankResult]:
        """Convert search results to rerank results."""
        rerank_results = []
        
        for i, result in enumerate(results):
            text = getattr(result, 'text', str(result))
            score = getattr(result, 'score', getattr(result, 'combined_score', 0.0))
            metadata = getattr(result, 'metadata', {})
            
            rerank_result = RerankResult(
                text=text,
                score=score,
                rank=i + 1,
                metadata=metadata,
                rerank_strategy='multi_stage',
                confidence=1.0,
                context_relevance=0.5
            )
            
            rerank_results.append(rerank_result)
        
        return rerank_results

class SemanticReranker:
    """Semantic reranking using embeddings."""
    
    def __init__(self, config: Dict[str, Any] = None):
        """Initialize semantic reranker."""
        self.config = config or {}
        self.enabled = self.config.get('enabled', True)
        
        if not self.enabled:
            logger.info("Semantic reranking is disabled")
            return
        
        logger.info("🚀 Semantic reranker initialized")
    
    def rerank(self, query: str, results: List[Any]) -> List[RerankResult]:
        """Rerank results using semantic similarity."""
        if not self.enabled or not results:
            return self._convert_to_rerank_results(results)
        
        logger.info(f"🔄 Semantic reranking {len(results)} results")
        
        reranked_results = []
        
        for i, result in enumerate(results):
            text = getattr(result, 'text', str(result))
            metadata = getattr(result, 'metadata', {})
            original_score = getattr(result, 'score', getattr(result, 'combined_score', 0.0))
            
            # Calculate semantic similarity
            semantic_score = self._calculate_semantic_similarity(query, text)
            
            # Combine with original score
            combined_score = (original_score + semantic_score) / 2
            
            rerank_result = RerankResult(
                text=text,
                score=combined_score,
                rank=i + 1,
                metadata=metadata,
                rerank_strategy='semantic',
                confidence=0.8,
                context_relevance=0.5
            )
            
            reranked_results.append(rerank_result)
        
        # Sort by combined score
        reranked_results.sort(key=lambda x: x.score, reverse=True)
        
        # Update ranks
        for i, result in enumerate(reranked_results):
            result.rank = i + 1
        
        logger.info(f"✅ Semantic reranking completed")
        return reranked_results
    
    def _calculate_semantic_similarity(self, query: str, text: str) -> float:
        """Calculate semantic similarity between query and text."""
        try:
            # Simple word overlap as fallback
            query_words = set(query.lower().split())
            text_words = set(text.lower().split())
            
            if not query_words or not text_words:
                return 0.0
            
            intersection = query_words.intersection(text_words)
            union = query_words.union(text_words)
            
            return len(intersection) / len(union) if union else 0.0
            
        except Exception as e:
            logger.warning(f"⚠️ Semantic similarity calculation failed: {e}")
            return 0.0
    
    def _convert_to_rerank_results(self, results: List[Any]) -> List[RerankResult]:
        """Convert search results to rerank results."""
        rerank_results = []
        
        for i, result in enumerate(results):
            text = getattr(result, 'text', str(result))
            score = getattr(result, 'score', getattr(result, 'combined_score', 0.0))
            metadata = getattr(result, 'metadata', {})
            
            rerank_result = RerankResult(
                text=text,
                score=score,
                rank=i + 1,
                metadata=metadata,
                rerank_strategy='semantic',
                confidence=1.0,
                context_relevance=0.5
            )
            
            rerank_results.append(rerank_result)
        
        return rerank_results

class FinalReranker:
    """Final reranking stage for result refinement."""
    
    def __init__(self, config: Dict[str, Any] = None):
        """Initialize final reranker."""
        self.config = config or {}
        self.enabled = self.config.get('enabled', True)
        
        if not self.enabled:
            logger.info("Final reranking is disabled")
            return
        
        logger.info("🚀 Final reranker initialized")
    
    def rerank(self, query: str, results: List[RerankResult]) -> List[RerankResult]:
        """Apply final reranking refinements."""
        if not self.enabled or not results:
            return results
        
        logger.info(f"🔄 Final reranking {len(results)} results")
        
        # Apply final refinements
        for result in results:
            # Boost scores for high-confidence results
            if result.confidence > 0.8:
                result.score *= 1.1
            
            # Boost scores for context-relevant results
            if result.context_relevance > 0.7:
                result.score *= 1.05
        
        # Re-sort by final scores
        results.sort(key=lambda x: x.score, reverse=True)
        
        # Update ranks
        for i, result in enumerate(results):
            result.rank = i + 1
        
        logger.info(f"✅ Final reranking completed")
        return results

def main():
    """Test the enhanced reranking module."""
    
    # Test configuration
    config = {
        'enabled': True,
        'top_k_before_rerank': 10,
        'top_k_after_rerank': 5,
        'score_threshold': 0.1,
        'strategy_weights': {
            'cross_encoder': 0.4,
            'semantic_similarity': 0.3,
            'keyword_overlap': 0.2,
            'context_relevance': 0.1
        }
    }
    
    # Initialize reranker
    reranker = ContextualReranker(config)
    
    # Test query and results
    query = "What are the three phases of wound healing?"
    test_results = [
        type('MockResult', (), {
            'text': 'The three phases of wound healing are inflammatory, proliferative, and remodeling phases.',
            'score': 0.8,
            'metadata': {'document_id': 'medical_manual'}
        })(),
        type('MockResult', (), {
            'text': 'Wound healing involves several stages including inflammation and tissue repair.',
            'score': 0.6,
            'metadata': {'document_id': 'general_guide'}
        })(),
        type('MockResult', (), {
            'text': 'Food storage techniques for long-term preservation.',
            'score': 0.4,
            'metadata': {'document_id': 'food_guide'}
        })()
    ]
    
    # Test context
    context = {
        'domain': 'medical',
        'document_type': 'manual',
        'topic': 'wound_healing'
    }
    
    try:
        print("🔍 Testing Enhanced Reranking")
        print("=" * 50)
        
        # Test contextual reranking
        print(f"📝 Query: {query}")
        print(f"📊 Original results: {len(test_results)}")
        
        reranked_results = reranker.rerank_with_context(query, test_results, context)
        
        print(f"✅ Reranked results: {len(reranked_results)}")
        
        for i, result in enumerate(reranked_results, 1):
            print(f"\n{i}. Score: {result.score:.3f} (Confidence: {result.confidence:.2f})")
            print(f"   Strategy: {result.rerank_strategy}")
            print(f"   Context Relevance: {result.context_relevance:.2f}")
            print(f"   Text: {result.text[:100]}...")
        
        # Test multi-stage reranking
        print("\n🔄 Testing Multi-Stage Reranking")
        print("=" * 50)
        
        multi_stage_config = {
            'stages': [
                {'type': 'contextual', 'enabled': True},
                {'type': 'semantic', 'enabled': True},
                {'type': 'final', 'enabled': True}
            ]
        }
        
        multi_stage_reranker = MultiStageReranker(multi_stage_config)
        multi_stage_results = multi_stage_reranker.rerank(query, test_results, context)
        
        print(f"✅ Multi-stage results: {len(multi_stage_results)}")
        
        for i, result in enumerate(multi_stage_results, 1):
            print(f"\n{i}. Score: {result.score:.3f}")
            print(f"   Strategy: {result.rerank_strategy}")
            print(f"   Text: {result.text[:100]}...")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
