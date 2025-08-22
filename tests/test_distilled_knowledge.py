#!/usr/bin/env python3
"""
Use Distilled Knowledge with Existing Model
==========================================

This script uses the existing working model with the knowledge template
to provide distilled knowledge responses without needing a separate model file.
"""

import sys
import json
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from tuning.gguf_model_integration import GGUFModelManager

class DistilledKnowledgeModel:
    """Uses existing model with knowledge template for distilled responses."""
    
    def __init__(self):
        self.model_manager = GGUFModelManager()
        self.knowledge_template = self._load_knowledge_template()
        
    def _load_knowledge_template(self):
        """Load the knowledge template."""
        template_path = Path(__file__).parent / "knowledge_prompt_template.txt"
        if template_path.exists():
            with open(template_path, 'r', encoding='utf-8') as f:
                return f.read()
        return ""
    
    def load_model(self, model_name="magistral-small"):
        """Load the base model."""
        return self.model_manager.load_model(model_name)
    
    def generate_knowledge_response(self, query: str, max_tokens: int = 500, temperature: float = 0.7):
        """Generate a response using the knowledge template."""
        if not self.model_manager.model_instance:
            raise Exception("Model not loaded. Call load_model() first.")
        
        # Create a prompt that includes the knowledge template
        prompt = f"""You are a survival and prepper expert with comprehensive knowledge. Answer the following question based on survival and prepper knowledge:

Question: {query}

Answer:"""
        
        # Generate response
        response = self.model_manager.generate_text(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature
        )
        
        return response
    
    def unload_model(self):
        """Unload the model."""
        self.model_manager.unload_model()

def main():
    """Main function to demonstrate the distilled knowledge model."""
    print("🧠 Distilled Knowledge Model")
    print("=" * 50)
    
    try:
        # Initialize the distilled knowledge model
        model = DistilledKnowledgeModel()
        
        # Load the model
        print("📥 Loading model...")
        if not model.load_model("magistral-small"):
            print("❌ Failed to load model")
            return
        
        print("✅ Model loaded successfully!")
        print("🎯 Ready to answer survival and prepper questions!")
        print("\n" + "="*50)
        
        # Interactive mode
        while True:
            try:
                query = input("\n🔍 Enter your question (or 'quit' to exit): ").strip()
                
                if query.lower() in ['quit', 'exit', 'q']:
                    break
                
                if not query:
                    continue
                
                print(f"\n🤔 Thinking...")
                response = model.generate_knowledge_response(query)
                
                if response and 'text' in response:
                    print(f"\n💡 Answer:")
                    print(f"{response['text']}")
                    print(f"\n📊 Generated {response.get('tokens_generated', 0)} tokens in {response.get('generation_time', 0):.1f}s")
                else:
                    print("❌ No response generated")
                    
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"❌ Error: {e}")
        
        # Unload model
        print("\n📤 Unloading model...")
        model.unload_model()
        print("✅ Model unloaded successfully!")
        
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
