# Cleanup and Optimization Plan

## Phase 1: File Cleanup and Organization

### Files to Remove (Temporary/Redundant)
1. **Demo files** - Multiple demo scripts with overlapping functionality
   - `demo_rag_quality_analysis.py`
   - `demo_rag_retrieval_only.py`
   - `demo_real_rag_local.py`
   - `demo_real_rag_system.py`
   - `demo_real_books_rag_improved.py`
   - `demo_real_books_rag.py`
   - `demo_simplified_working.py`
   - `demo_complete_system.py`

2. **Test files** - Redundant test scripts
   - `test_ensemble_fix.py`
   - `test_advanced_retrieval_no_cache.py`
   - `test_advanced_retrieval.py`
   - `test_enhanced_retrieval.py`
   - `test_specific.py`
   - `quick_test.py`
   - `test_retrieval.py`
   - `test_rag_build.py`
   - `test_integration.py`

3. **Fix files** - Temporary fix scripts
   - `disable_cache_fix.py`
   - `fix_cache_issue.py`
   - `fix_processed_text.py`

4. **Preprocessing files** - Redundant preprocessing scripts
   - `apply_advanced_preprocessing.py`
   - `apply_enhanced_preprocessing.py`
   - `enhanced_preprocessing.py`

### Files to Keep and Optimize
1. **Core functionality**
   - `master_pipeline.py` - Main orchestration
   - `enhanced_rag_pipeline.py` - Enhanced RAG pipeline
   - `query_optimization.py` - Query optimization
   - `advanced_preprocessing.py` - Advanced preprocessing
   - `simple_search.py` - Clean search interface

2. **Testing and validation**
   - `test_query_optimization.py` - Main test suite
   - `simple_query_test.py` - Simple testing

3. **Utilities**
   - `check_prerequisites.py` - Prerequisites checking
   - `file_inventory.py` - File management

## Phase 2: Memory Optimization

### Current Issues
- High RAM usage (20GB, 99% utilization)
- Inefficient batch processing
- Large search results cache

### Optimization Strategies
1. **Reduce batch sizes** in embedding generation
2. **Implement streaming** for large document processing
3. **Optimize caching** with TTL and size limits
4. **Add memory monitoring** and cleanup

## Phase 3: Query Optimization Enhancement

### Current State
- Basic query expansion implemented
- Multi-query generation working
- Ensemble search functional

### Enhancements Needed
1. **Query reformulation** improvements
2. **Domain-specific** query expansion
3. **Result fusion** optimization
4. **Performance metrics** tracking

## Phase 4: Reranking Enhancement

### Current State
- Cross-encoder reranking implemented
- Basic score normalization

### Enhancements Needed
1. **Advanced reranking** strategies
2. **Context-aware** reranking
3. **Multi-stage** reranking pipeline
4. **Performance optimization**

## Phase 5: Documentation and Organization

### Documentation Structure
1. **README.md** - Main documentation
2. **API_DOCUMENTATION.md** - API reference
3. **PERFORMANCE_GUIDE.md** - Performance tuning
4. **DEPLOYMENT_GUIDE.md** - Deployment instructions

### Code Organization
1. **src/** - Core source code
2. **tests/** - Test files
3. **docs/** - Documentation
4. **scripts/** - Utility scripts
5. **config/** - Configuration files

## Execution Order
1. **File cleanup** - Remove redundant files
2. **Memory optimization** - Implement memory-efficient processing
3. **Query optimization** - Enhance query processing
4. **Reranking enhancement** - Improve result ranking
5. **Documentation** - Generate comprehensive docs
6. **Final testing** - Validate all improvements
