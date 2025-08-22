#!/usr/bin/env python3
"""
GGUF Model Integration for Prepper AI Model
===========================================

This module integrates GGUF models for better text generation and inference.
Supports multiple GGUF models and provides a unified interface.
"""

import sys
import json
import time
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import numpy as np

# Add core to path
sys.path.append(str(Path(__file__).parent.parent))

from core.utils.config_manager import ConfigManager
from core.utils.path_manager import PathManager
from core.utils.logging_config import LoggingConfig
from core.utils.exceptions import ModelError

@dataclass
class GGUFModelConfig:
    """Configuration for a GGUF model."""
    name: str
    path: str
    model_type: str  # "llama", "qwen", "mistral", etc.
    context_length: int
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int
    repeat_penalty: float
    description: str

class GGUFModelManager:
    """Manages GGUF models and provides unified interface."""
    
    def __init__(self):
        self.config_manager = ConfigManager()
        self.path_manager = PathManager()
        self.logging_config = LoggingConfig()
        self.logger = self.logging_config.setup_logging("gguf_model_manager")
        
        # Available models
        self.available_models = {
            "gpt-oss-20b": GGUFModelConfig(
                name="gpt-oss-20b",
                path=r"E:\Projects\AI\llm-models\lmstudio-community\gpt-oss-20b-GGUF",
                model_type="llama",
                context_length=8192,
                max_tokens=2048,
                temperature=0.7,
                top_p=0.9,
                top_k=40,
                repeat_penalty=1.1,
                description="Large 20B parameter model, good for complex reasoning"
            ),
            "qwen3-4b-thinking": GGUFModelConfig(
                name="qwen3-4b-thinking",
                path=r"E:\Projects\AI\llm-models\lmstudio-community\Qwen3-4B-Thinking-2507-GGUF",
                model_type="qwen",
                context_length=8192,
                max_tokens=1024,
                temperature=0.8,
                top_p=0.9,
                top_k=40,
                repeat_penalty=1.1,
                description="4B parameter model with thinking capabilities, fast inference"
            ),
            "magistral-small": GGUFModelConfig(
                name="magistral-small",
                path=r"E:\Projects\AI\llm-models\lmstudio-community\Magistral-Small-2506-GGUF",
                model_type="mistral",
                context_length=8192,
                max_tokens=1024,
                temperature=0.7,
                top_p=0.9,
                top_k=40,
                repeat_penalty=1.1,
                description="Small but efficient model, good for quick responses"
            )
        }
        
        self.current_model = None
        self.model_instance = None
    
    def list_available_models(self) -> List[str]:
        """List all available models."""
        return list(self.available_models.keys())
    
    def get_model_config(self, model_name: str) -> Optional[GGUFModelConfig]:
        """Get configuration for a specific model."""
        return self.available_models.get(model_name)
    
    def load_model(self, model_name: str) -> bool:
        """Load a GGUF model."""
        try:
            if model_name not in self.available_models:
                raise ModelError(f"Model {model_name} not found")
            
            model_config = self.available_models[model_name]
            
            # Check if model path exists
            model_path = Path(model_config.path)
            if not model_path.exists():
                raise ModelError(f"Model path does not exist: {model_path}")
            
            # Try to import llama-cpp-python
            try:
                from llama_cpp import Llama
            except ImportError:
                self.logger.error("llama-cpp-python not installed. Installing...")
                import subprocess
                subprocess.check_call([sys.executable, "-m", "pip", "install", "llama-cpp-python"])
                from llama_cpp import Llama
            
            # Find the actual model file
            model_file = None
            for file in model_path.glob("*.gguf"):
                model_file = file
                break
            
            if not model_file:
                raise ModelError(f"No .gguf file found in {model_path}")
            
            # Load the model
            self.logger.info(f"Loading model: {model_name} from {model_file}")
            
            self.model_instance = Llama(
                model_path=str(model_file),
                n_ctx=model_config.context_length,
                n_threads=8,  # Adjust based on your CPU
                n_gpu_layers=35,  # Use GPU layers for faster inference
                verbose=False
            )
            
            self.current_model = model_config
            self.logger.info(f"Successfully loaded model: {model_name}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error loading model {model_name}: {e}")
            return False
    
    def unload_model(self):
        """Unload the current model to free memory."""
        if self.model_instance:
            try:
                # Clear the model instance
                del self.model_instance
                self.model_instance = None
                self.current_model = None
                
                # Force garbage collection
                import gc
                gc.collect()
                
                self.logger.info("Model unloaded and memory freed")
                return True
            except Exception as e:
                self.logger.error(f"Error unloading model: {e}")
                return False
        return True
    
    def generate_text(self, prompt: str, max_tokens: int = None, 
                     temperature: float = None, **kwargs) -> Dict[str, Any]:
        """Generate text using the loaded model."""
        if not self.model_instance:
            raise ModelError("No model loaded. Call load_model() first.")
        
        try:
            # Use model defaults if not specified
            if max_tokens is None:
                max_tokens = self.current_model.max_tokens
            if temperature is None:
                temperature = self.current_model.temperature
            
            # Prepare generation parameters
            generation_params = {
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": kwargs.get("top_p", self.current_model.top_p),
                "top_k": kwargs.get("top_k", self.current_model.top_k),
                "repeat_penalty": kwargs.get("repeat_penalty", self.current_model.repeat_penalty),
                "stop": kwargs.get("stop", ["\n\n", "Human:", "Assistant:"]),
                "echo": False
            }
            
            # Generate text
            start_time = time.time()
            response = self.model_instance(prompt, **generation_params)
            generation_time = time.time() - start_time
            
            # Extract the generated text
            generated_text = response["choices"][0]["text"].strip()
            
            return {
                "text": generated_text,
                "model": self.current_model.name,
                "tokens_generated": len(response["choices"][0]["text"].split()),
                "generation_time": generation_time,
                "prompt_tokens": response["usage"]["prompt_tokens"],
                "total_tokens": response["usage"]["total_tokens"]
            }
            
        except Exception as e:
            self.logger.error(f"Error generating text: {e}")
            raise ModelError(f"Text generation failed: {e}")
    
    def generate_rag_response(self, query: str, context: List[str], 
                            max_tokens: int = 1024) -> Dict[str, Any]:
        """Generate a response for RAG using context."""
        if not self.model_instance:
            raise ModelError("No model loaded. Call load_model() first.")
        
        try:
            # Create a RAG prompt
            context_text = "\n\n".join(context[:3])  # Use top 3 context pieces
            
            prompt = f"""Based on the following information, provide a comprehensive and accurate answer to the question.

Context Information:
{context_text}

Question: {query}

Answer:"""
            
            # Generate response
            result = self.generate_text(
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=0.7,
                stop=["\n\n", "Question:", "Context:"]
            )
            
            return {
                **result,
                "query": query,
                "context_used": len(context),
                "context_length": len(context_text)
            }
            
        except Exception as e:
            self.logger.error(f"Error generating RAG response: {e}")
            raise ModelError(f"RAG response generation failed: {e}")
    
    def benchmark_model(self, model_name: str, test_prompts: List[str]) -> Dict[str, Any]:
        """Benchmark a model's performance."""
        try:
            if not self.load_model(model_name):
                return {"error": f"Failed to load model {model_name}"}
            
            results = []
            total_time = 0
            total_tokens = 0
            
            for i, prompt in enumerate(test_prompts):
                self.logger.info(f"Benchmarking prompt {i+1}/{len(test_prompts)}")
                
                result = self.generate_text(prompt, max_tokens=256)
                results.append(result)
                
                total_time += result["generation_time"]
                total_tokens += result["tokens_generated"]
            
            avg_time = total_time / len(test_prompts)
            avg_tokens = total_tokens / len(test_prompts)
            tokens_per_second = total_tokens / total_time if total_time > 0 else 0
            
            return {
                "model": model_name,
                "total_prompts": len(test_prompts),
                "total_time": total_time,
                "total_tokens": total_tokens,
                "avg_generation_time": avg_time,
                "avg_tokens_per_response": avg_tokens,
                "tokens_per_second": tokens_per_second,
                "sample_responses": [r["text"][:100] + "..." for r in results[:3]]
            }
            
        except Exception as e:
            self.logger.error(f"Error benchmarking model {model_name}: {e}")
            return {"error": str(e)}

class GGUFInferenceEngine:
    """Enhanced inference engine using GGUF models."""
    
    def __init__(self, model_name: str = "qwen3-4b-thinking"):
        self.model_manager = GGUFModelManager()
        self.logger = self.model_manager.logger
        
        # Load the specified model
        if not self.model_manager.load_model(model_name):
            raise ModelError(f"Failed to load model: {model_name}")
        
        self.current_model = model_name
    
    def generate_text(self, prompt: str, max_tokens: int = 1024, 
                     temperature: float = 0.7) -> str:
        """Generate text using the loaded GGUF model."""
        try:
            result = self.model_manager.generate_text(
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature
            )
            return result["text"]
        except Exception as e:
            self.logger.error(f"Error in generate_text: {e}")
            return f"Error generating text: {e}"
    
    def generate_rag_response(self, query: str, context: List[str]) -> str:
        """Generate a RAG response using context."""
        try:
            result = self.model_manager.generate_rag_response(query, context)
            return result["text"]
        except Exception as e:
            self.logger.error(f"Error in generate_rag_response: {e}")
            return f"Error generating RAG response: {e}"
    
    def switch_model(self, model_name: str) -> bool:
        """Switch to a different model."""
        return self.model_manager.load_model(model_name)

def main():
    """Test the GGUF model integration."""
    print("🧪 Testing GGUF Model Integration")
    print("=" * 50)
    
    # List available models
    manager = GGUFModelManager()
    print(f"Available models: {manager.list_available_models()}")
    
    # Test each model
    test_prompts = [
        "What is the best way to purify water in survival situations?",
        "How to start a fire without matches?",
        "What should be in a 72-hour emergency kit?"
    ]
    
    for model_name in manager.list_available_models():
        print(f"\n🔍 Testing model: {model_name}")
        print("-" * 30)
        
        # Benchmark the model
        benchmark_result = manager.benchmark_model(model_name, test_prompts)
        
        if "error" in benchmark_result:
            print(f"❌ Error: {benchmark_result['error']}")
        else:
            print(f"✅ Model loaded successfully")
            print(f"📊 Performance:")
            print(f"   - Avg generation time: {benchmark_result['avg_generation_time']:.2f}s")
            print(f"   - Tokens per second: {benchmark_result['tokens_per_second']:.1f}")
            print(f"   - Avg tokens per response: {benchmark_result['avg_tokens_per_response']:.1f}")
            
            print(f"📝 Sample responses:")
            for i, response in enumerate(benchmark_result['sample_responses']):
                print(f"   {i+1}. {response}")
    
    print(f"\n🎉 GGUF Model Integration Test Complete!")

if __name__ == "__main__":
    main()
