"""
Text Generator for Inference Engine.

This module provides the core text generation functionality using loaded models.
"""

import logging
from typing import Tuple, Optional
from dataclasses import dataclass

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

logger = logging.getLogger(__name__)

@dataclass
class GenerationConfig:
    """Configuration for text generation."""
    max_length: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.1
    do_sample: bool = True
    pad_token_id: int = 50256
    eos_token_id: int = 50256

class TextGenerator:
    """Handles text generation using loaded models."""
    
    def __init__(self, model: AutoModelForCausalLM, tokenizer: AutoTokenizer, 
                 default_config: GenerationConfig):
        """Initialize the text generator.
        
        Args:
            model: Loaded model for text generation
            tokenizer: Tokenizer for text processing
            default_config: Default generation configuration
        """
        self.model = model
        self.tokenizer = tokenizer
        self.default_config = default_config
        
        # Set pad token if not set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        logger.info("TextGenerator initialized")
    
    def generate(self, prompt: str, config: Optional[GenerationConfig] = None) -> Tuple[str, int]:
        """Generate text based on a prompt.
        
        Args:
            prompt: Input prompt for text generation
            config: Generation configuration (uses default if None)
            
        Returns:
            Tuple of (generated_text, tokens_generated)
        """
        if config is None:
            config = self.default_config
        
        try:
            logger.debug(f"Generating text with prompt: {prompt[:100]}...")
            
            # Tokenize input
            inputs = self.tokenizer.encode(prompt, return_tensors="pt")
            
            # Move to same device as model
            device = next(self.model.parameters()).device
            inputs = inputs.to(device)
            
            # Generate text
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs,
                    max_length=config.max_length,
                    temperature=config.temperature,
                    top_p=config.top_p,
                    top_k=config.top_k,
                    repetition_penalty=config.repetition_penalty,
                    do_sample=config.do_sample,
                    pad_token_id=config.pad_token_id,
                    eos_token_id=config.eos_token_id,
                    num_return_sequences=1
                )
            
            # Decode generated text
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Calculate tokens generated (excluding input tokens)
            input_length = inputs.shape[1]
            tokens_generated = outputs.shape[1] - input_length
            
            # Remove input prompt from generated text
            if generated_text.startswith(prompt):
                generated_text = generated_text[len(prompt):].strip()
            
            logger.debug(f"Generated {tokens_generated} tokens")
            
            return generated_text, tokens_generated
            
        except Exception as e:
            logger.error(f"Text generation failed: {e}")
            raise
    
    def generate_with_stop_sequences(self, prompt: str, 
                                   stop_sequences: list,
                                   config: Optional[GenerationConfig] = None) -> Tuple[str, int]:
        """Generate text with custom stop sequences.
        
        Args:
            prompt: Input prompt for text generation
            stop_sequences: List of sequences to stop generation at
            config: Generation configuration (uses default if None)
            
        Returns:
            Tuple of (generated_text, tokens_generated)
        """
        if config is None:
            config = self.default_config
        
        try:
            logger.debug(f"Generating text with stop sequences: {stop_sequences}")
            
            # Tokenize input
            inputs = self.tokenizer.encode(prompt, return_tensors="pt")
            
            # Move to same device as model
            device = next(self.model.parameters()).device
            inputs = inputs.to(device)
            
            # Tokenize stop sequences
            stop_token_ids = []
            for stop_seq in stop_sequences:
                stop_tokens = self.tokenizer.encode(stop_seq, add_special_tokens=False)
                stop_token_ids.extend(stop_tokens)
            
            # Generate text
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs,
                    max_length=config.max_length,
                    temperature=config.temperature,
                    top_p=config.top_p,
                    top_k=config.top_k,
                    repetition_penalty=config.repetition_penalty,
                    do_sample=config.do_sample,
                    pad_token_id=config.pad_token_id,
                    eos_token_id=config.eos_token_id,
                    num_return_sequences=1,
                    stopping_criteria=None  # We'll handle stop sequences manually
                )
            
            # Decode generated text
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Calculate tokens generated
            input_length = inputs.shape[1]
            tokens_generated = outputs.shape[1] - input_length
            
            # Remove input prompt
            if generated_text.startswith(prompt):
                generated_text = generated_text[len(prompt):].strip()
            
            # Apply stop sequences
            for stop_seq in stop_sequences:
                if stop_seq in generated_text:
                    generated_text = generated_text.split(stop_seq)[0].strip()
                    break
            
            logger.debug(f"Generated {tokens_generated} tokens with stop sequences")
            
            return generated_text, tokens_generated
            
        except Exception as e:
            logger.error(f"Text generation with stop sequences failed: {e}")
            raise
    
    def generate_batch(self, prompts: list, 
                      config: Optional[GenerationConfig] = None) -> list:
        """Generate text for multiple prompts in batch.
        
        Args:
            prompts: List of input prompts
            config: Generation configuration (uses default if None)
            
        Returns:
            List of (generated_text, tokens_generated) tuples
        """
        if config is None:
            config = self.default_config
        
        results = []
        
        try:
            logger.info(f"Generating text for {len(prompts)} prompts in batch")
            
            for i, prompt in enumerate(prompts):
                try:
                    generated_text, tokens_generated = self.generate(prompt, config)
                    results.append((generated_text, tokens_generated))
                    logger.debug(f"Completed prompt {i+1}/{len(prompts)}")
                except Exception as e:
                    logger.error(f"Failed to generate text for prompt {i+1}: {e}")
                    results.append(("", 0))
            
            return results
            
        except Exception as e:
            logger.error(f"Batch text generation failed: {e}")
            raise
    
    def get_generation_stats(self) -> dict:
        """Get statistics about the text generator."""
        stats = {
            'model_device': str(next(self.model.parameters()).device),
            'vocab_size': self.tokenizer.vocab_size,
            'default_config': {
                'max_length': self.default_config.max_length,
                'temperature': self.default_config.temperature,
                'top_p': self.default_config.top_p,
                'top_k': self.default_config.top_k,
                'repetition_penalty': self.default_config.repetition_penalty
            }
        }
        
        return stats




