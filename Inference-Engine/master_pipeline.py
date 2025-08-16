#!/usr/bin/env python3
"""
Master RAG Pipeline Orchestrator

This script orchestrates the entire RAG pipeline in the correct order:
1. Advanced preprocessing of documents
2. RAG index building
3. Query optimization testing
4. Performance analysis and cleanup

Usage:
    python master_pipeline.py [--skip-preprocessing] [--skip-indexing] [--skip-testing] [--cleanup]
"""

import sys
import os
import time
import argparse
import logging
from pathlib import Path
from typing import Dict, Any, List
import json

# Add RAG pipeline to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'RAG-Pipeline', 'src'))

# Import our custom modules
from advanced_preprocessing import AdvancedPreprocessor
from enhanced_rag_pipeline import EnhancedRAGPipeline
from rag_pipeline import RAGPipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('master_pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class MasterPipeline:
    """Master orchestrator for the entire RAG pipeline."""
    
    def __init__(self, config: Dict[str, Any] = None):
        """Initialize the master pipeline."""
        self.config = config or {}
        self.start_time = time.time()
        self.step_results = {}
        
        # Define paths
        self.base_dir = Path(__file__).parent
        self.process_books_dir = self.base_dir.parent / "Process-Books"
        self.rag_pipeline_dir = self.base_dir.parent / "RAG-Pipeline"
        
        # Define data directories
        self.processed_data_dir = self.process_books_dir / "data" / "processed"
        self.enhanced_data_dir = self.process_books_dir / "data" / "enhanced"
        self.rag_ready_dir = self.process_books_dir / "data" / "rag_ready"
        self.vectorstore_dir = self.rag_pipeline_dir / "data" / "vectorstore"
        
        logger.info("Master Pipeline initialized")
        logger.info(f"Base directory: {self.base_dir}")
        logger.info(f"Process-Books directory: {self.process_books_dir}")
        logger.info(f"RAG-Pipeline directory: {self.rag_pipeline_dir}")
    
    def check_prerequisites(self) -> bool:
        """Check if all prerequisites are met."""
        logger.info("🔍 Checking prerequisites...")
        
        # Check if Process-Books data exists
        if not self.processed_data_dir.exists():
            logger.error(f"❌ Processed data directory not found: {self.processed_data_dir}")
            return False
        
        # Check if RAG-Pipeline exists
        if not self.rag_pipeline_dir.exists():
            logger.error(f"❌ RAG-Pipeline directory not found: {self.rag_pipeline_dir}")
            return False
        
        # Check for processed text files (they may be in subdirectories)
        processed_files = []
        for subdir in self.processed_data_dir.iterdir():
            if subdir.is_dir():
                subdir_files = list(subdir.glob("*_RAG_READY.txt"))
                processed_files.extend(subdir_files)
        
        if not processed_files:
            logger.error(f"❌ No processed text files found in: {self.processed_data_dir}")
            return False
        
        logger.info(f"✅ Found {len(processed_files)} processed text files")
        logger.info("✅ Prerequisites check passed")
        return True
    
    def step_1_advanced_preprocessing(self) -> bool:
        """Step 1: Apply advanced preprocessing to all documents."""
        logger.info("🚀 Step 1: Advanced Preprocessing")
        logger.info("=" * 60)
        
        try:
            # Create enhanced data directory
            self.enhanced_data_dir.mkdir(parents=True, exist_ok=True)
            
            # Initialize advanced preprocessor
            preprocessor = AdvancedPreprocessor()
            
            # Load processed books (they may be in subdirectories) Ending in RAG_READY.txt
            processed_files = []
            for subdir in self.processed_data_dir.iterdir():
                if subdir.is_dir():
                    subdir_files = list(subdir.glob("*_RAG_READY.txt"))
                    processed_files.extend(subdir_files)
            
            logger.info(f"📚 Processing {len(processed_files)} documents...")
            
            processed_count = 0
            for file_path in processed_files:
                try:
                    logger.info(f"📖 Processing: {file_path.name}")
                    
                    # Load text content
                    with open(file_path, 'r', encoding='utf-8') as f:
                        text_content = f.read()
                    
                    # Apply advanced preprocessing
                    processed_data = preprocessor.process_document(
                        text=text_content,
                        document_id=file_path.stem.replace('_processed', '')
                    )
                    
                    # Save enhanced document
                    preprocessor.save_enhanced_document(processed_data, self.enhanced_data_dir)
                    processed_count += 1
                    
                except Exception as e:
                    logger.error(f"❌ Error processing {file_path.name}: {e}")
                    continue
            
            self.step_results['preprocessing'] = {
                'processed_count': processed_count,
                'total_files': len(processed_files),
                'success_rate': processed_count / len(processed_files) if processed_files else 0
            }
            
            logger.info(f"✅ Advanced preprocessing completed: {processed_count}/{len(processed_files)} files")
            return True
            
        except Exception as e:
            logger.error(f"❌ Advanced preprocessing failed: {e}")
            return False
    
    def step_2_create_rag_files(self) -> bool:
        """Step 2: Create RAG-compatible files from enhanced data."""
        logger.info("🚀 Step 2: Create RAG-Compatible Files")
        logger.info("=" * 60)
        
        try:
            # Create RAG ready directory
            self.rag_ready_dir.mkdir(parents=True, exist_ok=True)
            
            # Find enhanced JSON files
            enhanced_files = list(self.enhanced_data_dir.glob("*_advanced.json"))
            logger.info(f"📚 Creating RAG files from {len(enhanced_files)} enhanced documents...")
            
            created_count = 0
            for file_path in enhanced_files:
                try:
                    logger.info(f"📄 Creating RAG file for: {file_path.name}")
                    
                    # Load enhanced data
                    with open(file_path, 'r', encoding='utf-8') as f:
                        enhanced_data = json.load(f)
                    
                    # Filter chunks based on quality
                    filtered_chunks = []
                    for chunk in enhanced_data.get('chunks', []):
                        metadata = chunk.get('metadata', {})
                        readability = metadata.get('readability_score', 0)
                        info_density = metadata.get('information_density', 0)
                        
                        if readability > 0.2 and info_density > 0.2:
                            filtered_chunks.append(chunk)
                    
                    # Create RAG-compatible text
                    rag_text = ""
                    for chunk in filtered_chunks:
                        rag_text += chunk.get('text', '') + "\n\n"
                    
                    # Create document directory
                    doc_name = file_path.stem.replace('_advanced', '')
                    doc_dir = self.rag_ready_dir / doc_name
                    doc_dir.mkdir(exist_ok=True)
                    
                    # Save RAG-compatible file
                    rag_filename = f"{doc_name}_RAG_READY.txt"
                    rag_file_path = doc_dir / rag_filename
                    
                    with open(rag_file_path, 'w', encoding='utf-8') as f:
                        f.write(rag_text.strip())
                    
                    # Save metadata
                    metadata_filename = f"{doc_name}_metadata.json"
                    metadata_file_path = doc_dir / metadata_filename
                    
                    with open(metadata_file_path, 'w', encoding='utf-8') as f:
                        json.dump(enhanced_data, f, indent=2, ensure_ascii=False)
                    
                    created_count += 1
                    
                except Exception as e:
                    logger.error(f"❌ Error creating RAG file for {file_path.name}: {e}")
                    continue
            
            self.step_results['rag_files'] = {
                'created_count': created_count,
                'total_files': len(enhanced_files),
                'success_rate': created_count / len(enhanced_files) if enhanced_files else 0
            }
            
            logger.info(f"✅ RAG file creation completed: {created_count}/{len(enhanced_files)} files")
            return True
            
        except Exception as e:
            logger.error(f"❌ RAG file creation failed: {e}")
            return False
    
    def step_3_rebuild_rag_index(self) -> bool:
        """Step 3: Rebuild RAG index with new data."""
        logger.info("🚀 Step 3: Rebuild RAG Index")
        logger.info("=" * 60)
        
        try:
            # Clear existing vector store
            if self.vectorstore_dir.exists():
                import shutil
                shutil.rmtree(self.vectorstore_dir)
                logger.info("🗑️ Cleared existing vector store")
            
            # Initialize RAG pipeline
            pipeline = RAGPipeline()
            
            # Build index with new data
            logger.info(f"🔨 Building RAG index from: {self.rag_ready_dir}")
            
            # Get RAG-ready files
            rag_files = list(self.rag_ready_dir.glob("*_RAG_READY.txt"))
            logger.info(f"📚 Found {len(rag_files)} RAG-ready files")
            
            # Build index
            pipeline.build_index(input_directory=self.rag_ready_dir)
            
            # Verify index
            stats = pipeline.get_document_stats()
            total_documents = stats.get('total_documents', 0)
            
            self.step_results['index_rebuild'] = {
                'total_documents': total_documents,
                'rag_files_processed': len(rag_files)
            }
            
            logger.info(f"✅ RAG index rebuilt successfully: {total_documents} documents")
            return True
            
        except Exception as e:
            logger.error(f"❌ RAG index rebuild failed: {e}")
            return False
    

    
    def step_4_test_query_optimization(self) -> bool:
        """Step 4: Test query optimization improvements."""
        logger.info("🚀 Step 4: Test Query Optimization")
        logger.info("=" * 60)
        
        try:
            # Import test function
            from test_query_optimization import test_query_optimization
            
            # Run the test
            logger.info("🧪 Running query optimization tests...")
            test_query_optimization()
            
            self.step_results['query_optimization_test'] = {
                'status': 'completed',
                'test_file': 'test_query_optimization.py'
            }
            
            logger.info("✅ Query optimization testing completed")
            return True
            
        except Exception as e:
            logger.error(f"❌ Query optimization testing failed: {e}")
            return False
    

    
    def generate_documentation(self) -> None:
        """Generate comprehensive documentation."""
        logger.info("📚 Generating Documentation")
        logger.info("=" * 60)
        
        try:
            # Create documentation directory
            docs_dir = self.base_dir / "docs"
            docs_dir.mkdir(exist_ok=True)
            
            # Generate README
            readme_content = self._generate_readme()
            with open(docs_dir / "README.md", 'w', encoding='utf-8') as f:
                f.write(readme_content)
            
            # Generate pipeline documentation
            pipeline_docs = self._generate_pipeline_docs()
            with open(docs_dir / "PIPELINE.md", 'w', encoding='utf-8') as f:
                f.write(pipeline_docs)
            
            # Generate usage guide
            usage_guide = self._generate_usage_guide()
            with open(docs_dir / "USAGE.md", 'w', encoding='utf-8') as f:
                f.write(usage_guide)
            
            logger.info("✅ Documentation generated successfully")
            
        except Exception as e:
            logger.error(f"❌ Documentation generation failed: {e}")
    
    def _generate_readme(self) -> str:
        """Generate main README content."""
        return f"""# Enhanced RAG Pipeline

## Overview
This enhanced RAG (Retrieval Augmented Generation) pipeline provides advanced document processing, query optimization, and intelligent retrieval capabilities.

## Features
- **Advanced Preprocessing**: Semantic chunking with content filtering and enrichment
- **Query Optimization**: Multi-query generation with expansion and reformulation
- **Enhanced Retrieval**: Ensemble search with intelligent result fusion
- **Performance Analysis**: Comprehensive testing and evaluation

## Pipeline Steps
1. **Advanced Preprocessing**: Process documents with semantic chunking
2. **RAG File Creation**: Generate optimized files for RAG indexing
3. **Index Rebuild**: Build vector store with enhanced content
4. **Query Optimization Testing**: Evaluate retrieval improvements

## Quick Start
```bash
# Run complete pipeline
python master_pipeline.py

# Run specific steps
python master_pipeline.py --skip-preprocessing --skip-indexing
```

## Results
- **Processed Documents**: {self.step_results.get('preprocessing', {}).get('processed_count', 0)}
- **RAG Files Created**: {self.step_results.get('rag_files', {}).get('created_count', 0)}
- **Index Documents**: {self.step_results.get('index_rebuild', {}).get('total_documents', 0)}

## Files Structure
```
Inference-Engine/
├── master_pipeline.py          # Main orchestration script
├── advanced_preprocessing.py   # Advanced document processing
├── enhanced_rag_pipeline.py    # Enhanced RAG with query optimization
├── query_optimization.py       # Query optimization module
├── test_query_optimization.py  # Performance testing
└── docs/                       # Generated documentation
```

## Performance
- **Query Optimization**: Multi-query and ensemble search strategies
- **Result Fusion**: Intelligent ranking and deduplication
- **Error Handling**: Robust error recovery and logging
"""

    def _generate_pipeline_docs(self) -> str:
        """Generate pipeline documentation."""
        return """# Pipeline Documentation

## Step 1: Advanced Preprocessing
The advanced preprocessing step applies sophisticated text processing:

### Features
- **Semantic Chunking**: Respects natural content boundaries
- **Content Filtering**: Removes low-quality and repetitive content
- **Semantic Enrichment**: Extracts topics, entities, and metadata
- **Quality Scoring**: Calculates readability and information density

### Configuration
```python
chunking_config = {{
    'min_chunk_size': 150,
    'max_chunk_size': 800,
    'min_word_count': 30,
    'min_sentence_count': 2
}}
```

## Step 2: RAG File Creation
Creates optimized files for RAG indexing:

### Process
1. Load enhanced JSON data
2. Filter chunks by quality metrics
3. Concatenate into RAG-compatible text
4. Save metadata for future reference

### Quality Filters
- Readability score > 0.2
- Information density > 0.2

## Step 3: Index Rebuild
Rebuilds the RAG index with enhanced content:

### Process
1. Clear existing vector store
2. Initialize RAG pipeline
3. Build index from RAG-ready files
4. Verify index statistics

## Step 4: Query Optimization Testing
Evaluates the performance improvements:

### Test Cases
- Medical queries (wound healing phases)
- Agricultural queries (beekeeping equipment)
- Food storage queries (common mistakes)
- Environmental queries (carbon emissions, renewable energy)

### Metrics
- Relevance rate
- Average score
- Response time
- Improvement analysis
"""

    def _generate_usage_guide(self) -> str:
        """Generate usage guide."""
        return """# Usage Guide

## Running the Complete Pipeline

### Automatic Execution
```bash
python master_pipeline.py
```

This runs all steps in the correct order:
1. Advanced preprocessing
2. RAG file creation
3. Index rebuild
4. Query optimization testing

### Selective Execution
```bash
# Skip preprocessing (use existing enhanced data)
python master_pipeline.py --skip-preprocessing

# Skip indexing (use existing index)
python master_pipeline.py --skip-indexing

# Skip testing (build only)
python master_pipeline.py --skip-testing

# Clean up temporary files
python master_pipeline.py --cleanup
```

## Individual Components

### Advanced Preprocessing
```python
from advanced_preprocessing import AdvancedPreprocessor

preprocessor = AdvancedPreprocessor()
processed_data = preprocessor.process_document(
    document_id="example",
    text_content="Your text here...",
    chunking_config={{...}}
)
```

### Enhanced RAG Pipeline
```python
from enhanced_rag_pipeline import EnhancedRAGPipeline

pipeline = EnhancedRAGPipeline()
results = pipeline.search_with_optimization(
    query="Your query here",
    top_k=5,
    strategy='multi_query'  # 'single', 'multi_query', 'ensemble'
)
```

### Query Optimization
```python
from query_optimization import QueryOptimizer

optimizer = QueryOptimizer()
result = optimizer.optimize_query("Your query here")
```

## Configuration

### Chunking Parameters
- `min_chunk_size`: Minimum characters per chunk
- `max_chunk_size`: Maximum characters per chunk
- `min_word_count`: Minimum words per chunk
- `min_sentence_count`: Minimum sentences per chunk

### Quality Filters
- `readability_score`: Flesch Reading Ease score
- `information_density`: Information density ratio

### Search Strategies
- `single`: Single optimized query
- `multi_query`: Multiple queries with fusion
- `ensemble`: Multiple retrieval methods

## Troubleshooting

### Common Issues
1. **Missing processed files**: Ensure Process-Books pipeline has run
2. **Index rebuild fails**: Check vector store permissions
3. **Query optimization errors**: Verify NLTK data is downloaded

### Logs
Check `master_pipeline.log` for detailed execution logs.

### Performance Tuning
- Adjust chunking parameters for your content
- Modify quality filters based on your needs
- Experiment with different search strategies
"""

    def cleanup_temp_files(self) -> None:
        """Clean up temporary files after successful execution."""
        logger.info("🧹 Cleaning up temporary files")
        logger.info("=" * 60)
        
        try:
            # List of files to potentially clean up (after verification)
            temp_files = [
                "test_rag_build.py",
                "quick_test.py",
                "test_specific.py",
                "test_enhanced_retrieval.py",
                "test_advanced_retrieval.py",
                "simple_query_test.py",
                "test_ensemble_fix.py"
            ]
            
            # Only clean up if all steps were successful
            if all(self.step_results.values()):
                logger.info("✅ All steps successful, cleaning up temporary files...")
                
                for filename in temp_files:
                    file_path = self.base_dir / filename
                    if file_path.exists():
                        file_path.unlink()
                        logger.info(f"🗑️ Removed: {filename}")
            else:
                logger.info("⚠️ Some steps failed, keeping temporary files for debugging")
                
        except Exception as e:
            logger.error(f"❌ Cleanup failed: {e}")
    
    def run_pipeline(self, skip_preprocessing: bool = False, 
                    skip_indexing: bool = False, 
                    skip_testing: bool = False,
                    cleanup: bool = False,
                    generate_docs: bool = False) -> bool:
        """Run the complete pipeline."""
        logger.info("🚀 Starting Master RAG Pipeline")
        logger.info("=" * 80)
        
        # Check prerequisites
        if not self.check_prerequisites():
            return False
        
        # Step 1: Advanced Preprocessing
        if not skip_preprocessing:
            if not self.step_1_advanced_preprocessing():
                logger.error("❌ Pipeline failed at Step 1")
                return False
        else:
            logger.info("⏭️ Skipping Step 1: Advanced Preprocessing")
        
        # Step 2: Create RAG Files
        if not self.step_2_create_rag_files():
            logger.error("❌ Pipeline failed at Step 2")
            return False
        
        # Step 3: Rebuild RAG Index
        if not skip_indexing:
            if not self.step_3_rebuild_rag_index():
                logger.error("❌ Pipeline failed at Step 3")
                return False
        else:
            logger.info("⏭️ Skipping Step 3: Index Rebuild")
        
        # Step 4: Test Query Optimization
        if not skip_testing:
            if not self.step_4_test_query_optimization():
                logger.error("❌ Pipeline failed at Step 4")
                return False
        else:
            logger.info("⏭️ Skipping Step 4: Query Optimization Testing")
        
        # Generate documentation if requested
        if generate_docs:
            self.generate_documentation()
        
        # Cleanup if requested
        if cleanup:
            self.cleanup_temp_files()
        
        # Final summary
        total_time = time.time() - self.start_time
        logger.info("🎉 Enhanced RAG Pipeline completed successfully!")
        logger.info(f"⏱️ Total execution time: {total_time:.2f} seconds")
        
        return True

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Master RAG Pipeline Orchestrator")
    parser.add_argument("--skip-preprocessing", action="store_true", 
                       help="Skip advanced preprocessing step")
    parser.add_argument("--skip-indexing", action="store_true", 
                       help="Skip RAG index rebuild step")
    parser.add_argument("--skip-testing", action="store_true", 
                       help="Skip query optimization testing step")
    parser.add_argument("--cleanup", action="store_true", 
                       help="Clean up temporary files after successful execution")
    parser.add_argument("--generate-docs", action="store_true", 
                       help="Generate documentation after successful pipeline execution")
    
    args = parser.parse_args()
    
    # Initialize and run pipeline
    pipeline = MasterPipeline()
    success = pipeline.run_pipeline(
        skip_preprocessing=args.skip_preprocessing,
        skip_indexing=args.skip_indexing,
        skip_testing=args.skip_testing,
        cleanup=args.cleanup,
        generate_docs=args.generate_docs
    )
    
    if success:
        print("\n🎉 Enhanced RAG Pipeline completed successfully!")
        if args.generate_docs:
            print("📚 Documentation generated in 'docs/' directory")
        print("🔍 Enhanced RAG system is ready for use!")
        sys.exit(0)
    else:
        print("\n❌ Pipeline failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()
