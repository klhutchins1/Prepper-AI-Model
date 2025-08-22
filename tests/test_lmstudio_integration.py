#!/usr/bin/env python3
"""
LM Studio RAG Integration
========================

Integrate the optimized RAG system with LM Studio's local API.
"""

import sys
import json
import requests
import time
from pathlib import Path

# Add core to path
sys.path.append(str(Path(__file__).parent.parent))

def lmstudio_rag_query(query: str, model_name: str = "magistral-small"):
    """Run RAG query using LM Studio's local API."""
    
    print(f"🔍 LM Studio RAG Query")
    print(f"Query: {query}")
    print(f"Model: {model_name}")
    print("=" * 50)
    
    try:
        # Load RAG pipeline
        print(f"📥 Loading RAG pipeline...")
        sys.path.append(str(Path(__file__).parent.parent / "RAG-Pipeline" / "src"))
        from rag_pipeline_updated import RAGPipeline
        
        rag_pipeline = RAGPipeline()
        if not rag_pipeline.initialize():
            print("❌ Failed to initialize RAG pipeline")
            return None
        
        print(f"✅ RAG pipeline loaded successfully")
        
        # Get RAG results
        rag_results = rag_pipeline.query(query, top_k=12)
        formatted_results = rag_results.get('results', [])
        
        if not formatted_results:
            print("❌ No RAG results found")
            return None
        
        # Load config to get the optimized prompt template
        config_path = Path("../core/config/rag_config.json")
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        # Use the optimized prompt template from config
        context = "\n\n".join([r.get('content', '') for r in formatted_results[:3]])
        prompt_template = config.get('generation', {}).get('prompt_template', 
            "Answer this question: {query}\n\nContext:\n{context}\n\nAnswer:")
        prompt = prompt_template.format(query=query, context=context)
        
        print(f"📄 Generated prompt ({len(prompt)} chars)")
        print(f"📊 Context: {len(context)} chars from {len(formatted_results)} documents")
        
        # Get generation parameters from config
        generation_config = config.get('generation', {})
        max_tokens = generation_config.get('max_tokens', 1024)
        temperature = generation_config.get('temperature', 0.7)
        top_p = generation_config.get('top_p', 0.9)
        
        # Prepare request for LM Studio API
        api_url = "http://localhost:1234/v1/chat/completions"
        
        payload = {
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stream": False
        }
        
        print(f"🚀 Sending request to LM Studio API...")
        print(f"   URL: {api_url}")
        print(f"   Max tokens: {max_tokens}")
        print(f"   Temperature: {temperature}")
        print(f"   Top_p: {top_p}")
        
        # Send request to LM Studio
        start_time = time.time()
        response = requests.post(api_url, json=payload, timeout=300)
        generation_time = time.time() - start_time
        
        if response.status_code == 200:
            result = response.json()
            response_text = result['choices'][0]['message']['content']
            
            print(f"✅ Response received in {generation_time:.1f}s")
            print(f"📊 Generated {len(response_text.split())} words")
            
            # Evaluate quality
            from enhanced_evaluation import EnhancedQueryEvaluator
            evaluator = EnhancedQueryEvaluator()
            evaluation = evaluator.evaluate_comprehensive(query, [{'content': response_text}])
            
            print(f"\n🎯 LM STUDIO RAG RESPONSE")
            print("=" * 60)
            print(f"Query: {query}")
            print(f"Model: {model_name}")
            print(f"Generation Time: {generation_time:.1f}s")
            print(f"\nResponse:")
            print(response_text)
            print(f"\nQuality Score: {evaluation.overall_score:.3f}")
            print(f"   Relevance: {evaluation.relevance_score:.3f}")
            print(f"   Completeness: {evaluation.completeness_score:.3f}")
            print(f"   Coherence: {evaluation.coherence_score:.3f}")
            print(f"   Diversity: {evaluation.diversity_score:.3f}")
            print(f"   Specificity: {evaluation.specificity_score:.3f}")
            print(f"   Context Retention: {evaluation.context_retention_score:.3f}")
            
            return {
                'query': query,
                'response': response_text,
                'evaluation': evaluation,
                'generation_time': generation_time,
                'model': model_name,
                'rag_results_count': len(formatted_results)
            }
            
        else:
            print(f"❌ API Error: {response.status_code}")
            print(f"Response: {response.text}")
            return None
            
    except requests.exceptions.ConnectionError:
        print(f"❌ Connection Error: Cannot connect to LM Studio API")
        print(f"   Make sure LM Studio is running and the API is enabled")
        print(f"   Default API URL: http://localhost:1234")
        return None
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

def test_lmstudio_connection():
    """Test connection to LM Studio API."""
    
    print(f"🔧 Testing LM Studio API Connection")
    print("=" * 50)
    
    try:
        # Test basic connection
        response = requests.get("http://localhost:1234/v1/models", timeout=10)
        
        if response.status_code == 200:
            models = response.json()
            print(f"✅ Connected to LM Studio API")
            print(f"📋 Available models:")
            
            for model in models.get('data', []):
                print(f"   - {model.get('id', 'Unknown')}")
            
            return True
        else:
            print(f"❌ API Error: {response.status_code}")
            return False
            
    except requests.exceptions.ConnectionError:
        print(f"❌ Cannot connect to LM Studio API")
        print(f"   Make sure LM Studio is running and the API is enabled")
        print(f"   Default API URL: http://localhost:1234")
        return False
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def create_lmstudio_config():
    """Create LM Studio configuration file."""
    
    print(f"📝 Creating LM Studio Configuration")
    print("=" * 50)
    
    config = {
        "lmstudio": {
            "api_url": "http://localhost:1234/v1/chat/completions",
            "default_model": "magistral-small",
            "timeout": 300,
            "max_retries": 3
        },
        "rag": {
            "top_k": 12,
            "context_compression": True,
            "compression_ratio": 0.9,
            "max_context_length": 10000
        },
        "generation": {
            "max_tokens": 1024,
            "temperature": 0.7,
            "top_p": 0.9,
            "prompt_template": "Answer this question: {query}\n\nContext:\n{context}\n\nAnswer:"
        }
    }
    
    config_path = Path("lmstudio_rag_config.json")
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"✅ Created LM Studio config: {config_path}")
    return config_path

def create_lmstudio_setup_guide():
    """Create setup guide for LM Studio integration."""
    
    guide_content = """# LM Studio RAG Integration Setup Guide

## Prerequisites

1. **LM Studio Installed**: Download and install LM Studio from https://lmstudio.ai/
2. **Model Loaded**: Load the magistral-small model in LM Studio
3. **API Enabled**: Enable the local API in LM Studio settings

## Setup Steps

### 1. Enable LM Studio API
1. Open LM Studio
2. Go to Settings (gear icon)
3. Enable "Local Server"
4. Set port to 1234 (default)
5. Click "Start Server"

### 2. Load the Model
1. In LM Studio, go to "Local Models"
2. Download or load "magistral-small" model
3. Make sure it's loaded and ready

### 3. Test Connection
```bash
python lmstudio_rag_integration.py --test
```

### 4. Run RAG Query
```bash
python lmstudio_rag_integration.py "How to build a shelter in winter conditions?"
```

## Configuration

The system uses the optimized configuration:
- **Prompt Template**: Simple format for better responses
- **Max Tokens**: 1024 for detailed answers
- **Temperature**: 0.7 for balanced creativity
- **Top_p**: 0.9 for quality output

## Troubleshooting

### Connection Issues
- Make sure LM Studio is running
- Check that API is enabled on port 1234
- Verify model is loaded in LM Studio

### Model Issues
- Ensure magistral-small model is downloaded
- Check model is properly loaded
- Try restarting LM Studio

### Performance
- Generation time: ~30-60 seconds
- Response quality: 0.434+ score
- Word count: 90+ words typically

## Example Usage

```python
from lmstudio_rag_integration import lmstudio_rag_query

# Run a query
result = lmstudio_rag_query("How to purify water in wilderness?")
if result:
    print(f"Response: {result['response']}")
    print(f"Quality: {result['evaluation'].overall_score}")
```
"""
    
    guide_path = Path("LMSTUDIO_SETUP_GUIDE.md")
    with open(guide_path, 'w', encoding='utf-8') as f:
        f.write(guide_content)
    
    print(f"✅ Created setup guide: {guide_path}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="LM Studio RAG Integration")
    parser.add_argument("query", nargs="?", help="Query to process")
    parser.add_argument("--test", action="store_true", help="Test LM Studio connection")
    parser.add_argument("--setup", action="store_true", help="Create setup files")
    parser.add_argument("--model", default="magistral-small", help="Model name to use")
    
    args = parser.parse_args()
    
    if args.setup:
        create_lmstudio_config()
        create_lmstudio_setup_guide()
        print(f"\n🎉 Setup files created!")
        print(f"   Next: Enable LM Studio API and test connection")
        
    elif args.test:
        if test_lmstudio_connection():
            print(f"\n✅ LM Studio is ready for RAG queries!")
        else:
            print(f"\n❌ Please fix LM Studio connection issues")
            
    elif args.query:
        result = lmstudio_rag_query(args.query, args.model)
        if result:
            print(f"\n🎉 Query completed successfully!")
            print(f"   Quality Score: {result['evaluation'].overall_score:.3f}")
            print(f"   Generation Time: {result['generation_time']:.1f}s")
        else:
            print(f"\n❌ Query failed")
            
    else:
        print("Usage:")
        print("  python lmstudio_rag_integration.py --setup")
        print("  python lmstudio_rag_integration.py --test")
        print("  python lmstudio_rag_integration.py 'Your query here'")
        print("\nExample:")
        print("  python lmstudio_rag_integration.py 'How to build a shelter in winter conditions?'")


