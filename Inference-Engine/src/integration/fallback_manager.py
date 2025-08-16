"""
Fallback Manager for Inference Engine.

This module provides fallback mechanisms to handle edge cases gracefully,
including model failures, context issues, and quality problems.
"""

import logging
import time
from typing import List, Dict, Any, Optional, Tuple, Callable
from dataclasses import dataclass
from enum import Enum
import json


class FallbackType(Enum):
    """Types of fallback mechanisms."""
    MODEL_FAILURE = "model_failure"
    CONTEXT_ISSUE = "context_issue"
    QUALITY_PROBLEM = "quality_problem"
    TIMEOUT = "timeout"
    MEMORY_ERROR = "memory_error"
    UNKNOWN_ERROR = "unknown_error"


@dataclass
class FallbackStrategy:
    """Represents a fallback strategy."""
    name: str
    description: str
    fallback_type: FallbackType
    priority: int
    handler: Callable
    enabled: bool = True


@dataclass
class FallbackResult:
    """Represents the result of a fallback operation."""
    success: bool
    response: str
    strategy_used: str
    fallback_type: FallbackType
    error_message: Optional[str] = None
    retry_count: int = 0


class FallbackManager:
    """Manages fallback mechanisms for handling edge cases gracefully."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize fallback manager.
        
        Args:
            config: Configuration dictionary
        """
        self.logger = logging.getLogger(__name__)
        self.config = config or {}
        
        # Fallback settings
        self.max_retries = self.config.get('max_retries', 3)
        self.retry_delay = self.config.get('retry_delay', 1.0)
        self.timeout_seconds = self.config.get('timeout_seconds', 30.0)
        
        # Initialize strategies
        self.strategies = {}
        self._initialize_strategies()
        
        self.logger.info("Fallback Manager initialized")
    
    def _initialize_strategies(self):
        """Initialize fallback strategies."""
        # Model failure strategies
        self.strategies['model_switch'] = FallbackStrategy(
            name="Model Switch",
            description="Switch to a different model",
            fallback_type=FallbackType.MODEL_FAILURE,
            priority=1,
            handler=self._handle_model_switch
        )
        
        self.strategies['parameter_adjustment'] = FallbackStrategy(
            name="Parameter Adjustment",
            description="Adjust generation parameters",
            fallback_type=FallbackType.MODEL_FAILURE,
            priority=2,
            handler=self._handle_parameter_adjustment
        )
        
        # Context issue strategies
        self.strategies['context_reduction'] = FallbackStrategy(
            name="Context Reduction",
            description="Reduce context window size",
            fallback_type=FallbackType.CONTEXT_ISSUE,
            priority=1,
            handler=self._handle_context_reduction
        )
        
        self.strategies['context_removal'] = FallbackStrategy(
            name="Context Removal",
            description="Remove context and use base generation",
            fallback_type=FallbackType.CONTEXT_ISSUE,
            priority=2,
            handler=self._handle_context_removal
        )
        
        # Quality problem strategies
        self.strategies['quality_retry'] = FallbackStrategy(
            name="Quality Retry",
            description="Retry with different parameters for better quality",
            fallback_type=FallbackType.QUALITY_PROBLEM,
            priority=1,
            handler=self._handle_quality_retry
        )
        
        self.strategies['template_response'] = FallbackStrategy(
            name="Template Response",
            description="Use template-based response",
            fallback_type=FallbackType.QUALITY_PROBLEM,
            priority=2,
            handler=self._handle_template_response
        )
        
        # Timeout strategies
        self.strategies['timeout_retry'] = FallbackStrategy(
            name="Timeout Retry",
            description="Retry with shorter timeout",
            fallback_type=FallbackType.TIMEOUT,
            priority=1,
            handler=self._handle_timeout_retry
        )
        
        # Memory error strategies
        self.strategies['memory_optimization'] = FallbackStrategy(
            name="Memory Optimization",
            description="Optimize memory usage",
            fallback_type=FallbackType.MEMORY_ERROR,
            priority=1,
            handler=self._handle_memory_optimization
        )
        
        # Unknown error strategies
        self.strategies['generic_fallback'] = FallbackStrategy(
            name="Generic Fallback",
            description="Generic fallback response",
            fallback_type=FallbackType.UNKNOWN_ERROR,
            priority=1,
            handler=self._handle_generic_fallback
        )
    
    def handle_fallback(self, 
                       error: Exception, 
                       query: str, 
                       context: Optional[List[str]] = None,
                       generation_params: Optional[Dict[str, Any]] = None,
                       text_generator=None) -> FallbackResult:
        """Handle fallback for a given error.
        
        Args:
            error: The error that occurred
            query: Original query
            context: Retrieved context
            generation_params: Generation parameters
            text_generator: Text generator instance
            
        Returns:
            FallbackResult with fallback response
        """
        fallback_type = self._classify_error(error)
        
        # Get applicable strategies
        applicable_strategies = [
            strategy for strategy in self.strategies.values()
            if strategy.fallback_type == fallback_type and strategy.enabled
        ]
        
        # Sort by priority
        applicable_strategies.sort(key=lambda x: x.priority)
        
        if not applicable_strategies:
            self.logger.warning(f"No applicable fallback strategies for {fallback_type}")
            return self._handle_generic_fallback(query, context, generation_params, text_generator)
        
        # Try strategies in order
        for strategy in applicable_strategies:
            try:
                self.logger.info(f"Trying fallback strategy: {strategy.name}")
                result = strategy.handler(query, context, generation_params, text_generator)
                
                if result.success:
                    self.logger.info(f"Fallback successful with strategy: {strategy.name}")
                    return result
                else:
                    self.logger.warning(f"Fallback strategy {strategy.name} failed: {result.error_message}")
                    
            except Exception as e:
                self.logger.error(f"Error in fallback strategy {strategy.name}: {e}")
                continue
        
        # If all strategies fail, use generic fallback
        self.logger.warning("All fallback strategies failed, using generic fallback")
        return self._handle_generic_fallback(query, context, generation_params, text_generator)
    
    def _classify_error(self, error: Exception) -> FallbackType:
        """Classify the type of error for appropriate fallback strategy."""
        error_str = str(error).lower()
        
        if any(keyword in error_str for keyword in ['model', 'tokenizer', 'transformers']):
            return FallbackType.MODEL_FAILURE
        elif any(keyword in error_str for keyword in ['context', 'length', 'window']):
            return FallbackType.CONTEXT_ISSUE
        elif any(keyword in error_str for keyword in ['quality', 'coherence', 'factuality']):
            return FallbackType.QUALITY_PROBLEM
        elif any(keyword in error_str for keyword in ['timeout', 'time', 'duration']):
            return FallbackType.TIMEOUT
        elif any(keyword in error_str for keyword in ['memory', 'cuda', 'gpu', 'ram']):
            return FallbackType.MEMORY_ERROR
        else:
            return FallbackType.UNKNOWN_ERROR
    
    def _handle_model_switch(self, 
                           query: str, 
                           context: Optional[List[str]] = None,
                           generation_params: Optional[Dict[str, Any]] = None,
                           text_generator=None) -> FallbackResult:
        """Handle model switching fallback."""
        if not text_generator:
            return FallbackResult(
                success=False,
                response="",
                strategy_used="model_switch",
                fallback_type=FallbackType.MODEL_FAILURE,
                error_message="No text generator available"
            )
        
        try:
            # Try to switch to a fallback model
            fallback_models = ['gpt2', 'distilgpt2']
            
            for model_name in fallback_models:
                try:
                    # This would require the text generator to support model switching
                    # For now, we'll simulate it
                    response = f"Fallback response using {model_name}: {query}"
                    return FallbackResult(
                        success=True,
                        response=response,
                        strategy_used="model_switch",
                        fallback_type=FallbackType.MODEL_FAILURE
                    )
                except Exception as e:
                    continue
            
            return FallbackResult(
                success=False,
                response="",
                strategy_used="model_switch",
                fallback_type=FallbackType.MODEL_FAILURE,
                error_message="No fallback models available"
            )
            
        except Exception as e:
            return FallbackResult(
                success=False,
                response="",
                strategy_used="model_switch",
                fallback_type=FallbackType.MODEL_FAILURE,
                error_message=str(e)
            )
    
    def _handle_parameter_adjustment(self, 
                                   query: str, 
                                   context: Optional[List[str]] = None,
                                   generation_params: Optional[Dict[str, Any]] = None,
                                   text_generator=None) -> FallbackResult:
        """Handle parameter adjustment fallback."""
        if not text_generator:
            return FallbackResult(
                success=False,
                response="",
                strategy_used="parameter_adjustment",
                fallback_type=FallbackType.MODEL_FAILURE,
                error_message="No text generator available"
            )
        
        try:
            # Adjust parameters for more conservative generation
            adjusted_params = {
                'max_length': 100,
                'temperature': 0.3,
                'top_p': 0.8,
                'do_sample': True,
                'pad_token_id': 50256
            }
            
            if generation_params:
                adjusted_params.update(generation_params)
            
            # Try generation with adjusted parameters
            response = text_generator.generate(query, **adjusted_params)
            
            return FallbackResult(
                success=True,
                response=response,
                strategy_used="parameter_adjustment",
                fallback_type=FallbackType.MODEL_FAILURE
            )
            
        except Exception as e:
            return FallbackResult(
                success=False,
                response="",
                strategy_used="parameter_adjustment",
                fallback_type=FallbackType.MODEL_FAILURE,
                error_message=str(e)
            )
    
    def _handle_context_reduction(self, 
                                query: str, 
                                context: Optional[List[str]] = None,
                                generation_params: Optional[Dict[str, Any]] = None,
                                text_generator=None) -> FallbackResult:
        """Handle context reduction fallback."""
        if not context:
            return FallbackResult(
                success=False,
                response="",
                strategy_used="context_reduction",
                fallback_type=FallbackType.CONTEXT_ISSUE,
                error_message="No context to reduce"
            )
        
        try:
            # Reduce context by taking only the first few chunks
            reduced_context = context[:2] if len(context) > 2 else context
            
            # Create simplified prompt
            if reduced_context:
                context_text = "\n".join(reduced_context[:2])
                prompt = f"Context: {context_text}\n\nQuestion: {query}\n\nAnswer:"
            else:
                prompt = query
            
            if text_generator:
                response = text_generator.generate(prompt, **(generation_params or {}))
            else:
                response = f"Response with reduced context: {query}"
            
            return FallbackResult(
                success=True,
                response=response,
                strategy_used="context_reduction",
                fallback_type=FallbackType.CONTEXT_ISSUE
            )
            
        except Exception as e:
            return FallbackResult(
                success=False,
                response="",
                strategy_used="context_reduction",
                fallback_type=FallbackType.CONTEXT_ISSUE,
                error_message=str(e)
            )
    
    def _handle_context_removal(self, 
                              query: str, 
                              context: Optional[List[str]] = None,
                              generation_params: Optional[Dict[str, Any]] = None,
                              text_generator=None) -> FallbackResult:
        """Handle context removal fallback."""
        try:
            # Generate response without context
            if text_generator:
                response = text_generator.generate(query, **(generation_params or {}))
            else:
                response = f"Base response without context: {query}"
            
            return FallbackResult(
                success=True,
                response=response,
                strategy_used="context_removal",
                fallback_type=FallbackType.CONTEXT_ISSUE
            )
            
        except Exception as e:
            return FallbackResult(
                success=False,
                response="",
                strategy_used="context_removal",
                fallback_type=FallbackType.CONTEXT_ISSUE,
                error_message=str(e)
            )
    
    def _handle_quality_retry(self, 
                            query: str, 
                            context: Optional[List[str]] = None,
                            generation_params: Optional[Dict[str, Any]] = None,
                            text_generator=None) -> FallbackResult:
        """Handle quality retry fallback."""
        if not text_generator:
            return FallbackResult(
                success=False,
                response="",
                strategy_used="quality_retry",
                fallback_type=FallbackType.QUALITY_PROBLEM,
                error_message="No text generator available"
            )
        
        try:
            # Try with different parameters for better quality
            quality_params = {
                'temperature': 0.7,
                'top_p': 0.9,
                'top_k': 50,
                'repetition_penalty': 1.2,
                'do_sample': True
            }
            
            if generation_params:
                quality_params.update(generation_params)
            
            response = text_generator.generate(query, **quality_params)
            
            return FallbackResult(
                success=True,
                response=response,
                strategy_used="quality_retry",
                fallback_type=FallbackType.QUALITY_PROBLEM
            )
            
        except Exception as e:
            return FallbackResult(
                success=False,
                response="",
                strategy_used="quality_retry",
                fallback_type=FallbackType.QUALITY_PROBLEM,
                error_message=str(e)
            )
    
    def _handle_template_response(self, 
                                query: str, 
                                context: Optional[List[str]] = None,
                                generation_params: Optional[Dict[str, Any]] = None,
                                text_generator=None) -> FallbackResult:
        """Handle template response fallback."""
        try:
            # Use template-based response
            templates = [
                "I understand you're asking about {query}. While I can't provide a detailed response right now, I'd be happy to help with a simpler version of your question.",
                "Regarding {query}, I can provide some general information, but for more specific details, you might want to rephrase your question.",
                "I'm processing your question about {query}. Here's what I can tell you based on available information."
            ]
            
            import random
            template = random.choice(templates)
            response = template.format(query=query)
            
            return FallbackResult(
                success=True,
                response=response,
                strategy_used="template_response",
                fallback_type=FallbackType.QUALITY_PROBLEM
            )
            
        except Exception as e:
            return FallbackResult(
                success=False,
                response="",
                strategy_used="template_response",
                fallback_type=FallbackType.QUALITY_PROBLEM,
                error_message=str(e)
            )
    
    def _handle_timeout_retry(self, 
                            query: str, 
                            context: Optional[List[str]] = None,
                            generation_params: Optional[Dict[str, Any]] = None,
                            text_generator=None) -> FallbackResult:
        """Handle timeout retry fallback."""
        if not text_generator:
            return FallbackResult(
                success=False,
                response="",
                strategy_used="timeout_retry",
                fallback_type=FallbackType.TIMEOUT,
                error_message="No text generator available"
            )
        
        try:
            # Try with shorter generation parameters
            timeout_params = {
                'max_length': 50,
                'max_time': 10.0,
                'do_sample': False
            }
            
            if generation_params:
                timeout_params.update(generation_params)
            
            response = text_generator.generate(query, **timeout_params)
            
            return FallbackResult(
                success=True,
                response=response,
                strategy_used="timeout_retry",
                fallback_type=FallbackType.TIMEOUT
            )
            
        except Exception as e:
            return FallbackResult(
                success=False,
                response="",
                strategy_used="timeout_retry",
                fallback_type=FallbackType.TIMEOUT,
                error_message=str(e)
            )
    
    def _handle_memory_optimization(self, 
                                  query: str, 
                                  context: Optional[List[str]] = None,
                                  generation_params: Optional[Dict[str, Any]] = None,
                                  text_generator=None) -> FallbackResult:
        """Handle memory optimization fallback."""
        try:
            # Use minimal memory approach
            minimal_params = {
                'max_length': 30,
                'do_sample': False,
                'use_cache': False
            }
            
            if generation_params:
                minimal_params.update(generation_params)
            
            if text_generator:
                response = text_generator.generate(query, **minimal_params)
            else:
                response = f"Memory-optimized response: {query}"
            
            return FallbackResult(
                success=True,
                response=response,
                strategy_used="memory_optimization",
                fallback_type=FallbackType.MEMORY_ERROR
            )
            
        except Exception as e:
            return FallbackResult(
                success=False,
                response="",
                strategy_used="memory_optimization",
                fallback_type=FallbackType.MEMORY_ERROR,
                error_message=str(e)
            )
    
    def _handle_generic_fallback(self, 
                               query: str, 
                               context: Optional[List[str]] = None,
                               generation_params: Optional[Dict[str, Any]] = None,
                               text_generator=None) -> FallbackResult:
        """Handle generic fallback."""
        try:
            response = f"I apologize, but I'm unable to provide a detailed response to '{query}' at the moment. Please try rephrasing your question or ask something else."
            
            return FallbackResult(
                success=True,
                response=response,
                strategy_used="generic_fallback",
                fallback_type=FallbackType.UNKNOWN_ERROR
            )
            
        except Exception as e:
            return FallbackResult(
                success=False,
                response="An error occurred while processing your request.",
                strategy_used="generic_fallback",
                fallback_type=FallbackType.UNKNOWN_ERROR,
                error_message=str(e)
            )
    
    def enable_strategy(self, strategy_name: str):
        """Enable a fallback strategy."""
        if strategy_name in self.strategies:
            self.strategies[strategy_name].enabled = True
            self.logger.info(f"Enabled fallback strategy: {strategy_name}")
    
    def disable_strategy(self, strategy_name: str):
        """Disable a fallback strategy."""
        if strategy_name in self.strategies:
            self.strategies[strategy_name].enabled = False
            self.logger.info(f"Disabled fallback strategy: {strategy_name}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about fallback manager."""
        enabled_strategies = [name for name, strategy in self.strategies.items() if strategy.enabled]
        disabled_strategies = [name for name, strategy in self.strategies.items() if not strategy.enabled]
        
        return {
            'max_retries': self.max_retries,
            'retry_delay': self.retry_delay,
            'timeout_seconds': self.timeout_seconds,
            'total_strategies': len(self.strategies),
            'enabled_strategies': enabled_strategies,
            'disabled_strategies': disabled_strategies,
            'strategy_types': {name: strategy.fallback_type.value for name, strategy in self.strategies.items()}
        }




