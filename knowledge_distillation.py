#!/usr/bin/env python3
"""
Knowledge Distillation System
=============================

This script provides a simple way to use your RAG system's knowledge without
needing the full RAG infrastructure. It uses your existing Magistral-Small model
with a knowledge template extracted from your RAG system.

Usage:
    python knowledge_distillation.py
"""

import sys
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

# Add core to path
sys.path.append(str(Path(__file__).parent))

from core.utils.config_manager import ConfigManager
from core.utils.path_manager import PathManager
from core.utils.logging_config import LoggingConfig
from core.utils.exceptions import DataError
from tuning.gguf_model_integration import GGUFModelManager

@dataclass
class KnowledgeResponse:
    """Response from the knowledge distillation system."""
    query: str
    answer: str
    confidence: float
    tokens_generated: int
    response_time: float

class KnowledgeDistillationSystem:
    """Simple knowledge distillation system using existing model with knowledge template."""
    
    def __init__(self):
        """Initialize the knowledge distillation system."""
        self.config_manager = ConfigManager()
        self.path_manager = PathManager()
        self.logging_config = LoggingConfig()
        
        # Initialize model manager
        self.model_manager = GGUFModelManager()
        self.model_loaded = False
        
        # Load knowledge template
        self.knowledge_template = self._load_knowledge_template()
        
    def _load_knowledge_template(self) -> str:
        """Load the knowledge template from the RAG system."""
        template_path = Path("data/knowledge_distillation/knowledge_prompt_template.txt")
        
        if not template_path.exists():
            raise FileNotFoundError(f"Knowledge template not found: {template_path}")
            
        with open(template_path, 'r', encoding='utf-8') as f:
            return f.read()
    
    def load_model(self) -> bool:
        """Load the Magistral-Small model."""
        if self.model_loaded:
            return True
            
        print("📥 Loading model...")
        success = self.model_manager.load_model("magistral-small")
        
        if success:
            self.model_loaded = True
            print("✅ Model loaded successfully!")
            return True
        else:
            print("❌ Failed to load model")
            return False
    
    def unload_model(self):
        """Unload the model to free memory."""
        if self.model_loaded:
            print("📤 Unloading model...")
            self.model_manager.unload_model()
            self.model_loaded = False
            print("✅ Model unloaded successfully!")
    
    def query(self, question: str, max_tokens: int = 500, temperature: float = 0.7) -> Optional[KnowledgeResponse]:
        """Query the knowledge distillation system."""
        if not self.model_loaded:
            print("❌ Model not loaded. Call load_model() first.")
            return None
        
        import time
        start_time = time.time()
        
        # Create the prompt with knowledge context
        prompt = f"""You are a survival and prepper expert with comprehensive knowledge about wilderness survival, emergency preparedness, and self-sufficiency.

Here is some of your knowledge base:

{self.knowledge_template}

Based on this knowledge, answer the following question:

Question: {question}

Answer:"""
        
        print("🤔 Thinking...")
        
        try:
            # Generate response
            response = self.model_manager.generate_text(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=0.9
            )
            
            end_time = time.time()
            response_time = end_time - start_time
            
            if response and 'text' in response:
                answer = response['text'].strip()
                tokens_generated = response.get('usage', {}).get('completion_tokens', 0)
                
                # Simple confidence calculation based on response length and quality
                confidence = min(0.9, len(answer) / 100) if answer else 0.0
                
                return KnowledgeResponse(
                    query=question,
                    answer=answer,
                    confidence=confidence,
                    tokens_generated=tokens_generated,
                    response_time=response_time
                )
            else:
                print("❌ No response generated")
                return None
                
        except Exception as e:
            print(f"❌ Error generating response: {e}")
            return None
    
    def interactive_mode(self):
        """Run the system in interactive mode."""
        print("🧠 Knowledge Distillation System")
        print("=" * 50)
        print("📥 Loading model...")
        
        if not self.load_model():
            return
        
        print("🎯 Ready to answer survival and prepper questions!")
        print("=" * 50)
        
        while True:
            try:
                question = input("\n🔍 Enter your question (or 'quit' to exit): ").strip()
                
                if question.lower() in ['quit', 'exit', 'q']:
                    break
                
                if not question:
                    continue
                
                response = self.query(question)
                
                if response:
                    print(f"\n💡 Answer:")
                    print(response.answer)
                    print(f"\n📊 Generated {response.tokens_generated} tokens in {response.response_time:.1f}s")
                    print(f"🎯 Confidence: {response.confidence:.2f}")
                else:
                    print("❌ No response generated")
                    
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
        
        self.unload_model()
        print("✅ Session completed!")

def main():
    """Main function to run the knowledge distillation system."""
    try:
        system = KnowledgeDistillationSystem()
        system.interactive_mode()
    except Exception as e:
        print(f"❌ Failed to start knowledge distillation system: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
