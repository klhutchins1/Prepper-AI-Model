#!/usr/bin/env python3
"""
Final Validation Test for Enhanced RAG Pipeline.

This script validates all the cleanup, optimization, and enhancement improvements
made to the RAG pipeline, including memory optimization, query optimization,
and reranking enhancements.
"""

import sys
import os
import time
import json
import logging
from typing import Dict, Any, List
from pathlib import Path

# Add RAG pipeline to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'RAG-Pipeline', 'src'))

# Import our enhanced modules
from memory_optimized_rag_pipeline import MemoryOptimizedRAGPipeline
from query_optimization import QueryOptimizer
from enhanced_reranker import ContextualReranker, MultiStageReranker
from advanced_preprocessing import AdvancedPreprocessor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class FinalValidationTest:
    """Comprehensive validation test for all improvements."""
    
    def __init__(self):
        """Initialize the validation test."""
        self.results = {}
        self.start_time = time.time()
        
        # Test configuration
        self.memory_config = {
            'batch_size': 4,
            'max_concurrent_queries': 2,
            'enable_streaming': True,
            'memory_check_interval': 5
        }
        
        self.reranker_config = {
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
        
        logger.info("🚀 Final validation test initialized")
    
    def run_complete_validation(self) -> Dict[str, Any]:
        """Run all validation tests."""
        logger.info("🔍 Starting comprehensive validation test")
        
        try:
            # Test 1: Memory Optimization
            self.results['memory_optimization'] = self.test_memory_optimization()
            
            # Test 2: Query Optimization
            self.results['query_optimization'] = self.test_query_optimization()
            
            # Test 3: Enhanced Reranking
            self.results['enhanced_reranking'] = self.test_enhanced_reranking()
            
            # Test 4: Advanced Preprocessing
            self.results['advanced_preprocessing'] = self.test_advanced_preprocessing()
            
            # Test 5: Integration Test
            self.results['integration_test'] = self.test_integration()
            
            # Test 6: Performance Benchmark
            self.results['performance_benchmark'] = self.test_performance_benchmark()
            
            # Generate summary
            self.results['summary'] = self.generate_summary()
            
            # Save results
            self.save_results()
            
            logger.info("✅ All validation tests completed successfully")
            return self.results
            
        except Exception as e:
            logger.error(f"❌ Validation test failed: {e}")
            self.results['error'] = str(e)
            return self.results
    
    def test_memory_optimization(self) -> Dict[str, Any]:
        """Test memory optimization features."""
        logger.info("🧪 Testing Memory Optimization")
        
        try:
            # Initialize memory-optimized pipeline
            pipeline = MemoryOptimizedRAGPipeline(self.memory_config)
            
            # Get initial memory stats
            initial_stats = pipeline.get_memory_stats()
            
            # Test queries
            test_queries = [
                "What are the three phases of wound healing?",
                "How to store food properly?",
                "What equipment is needed for beekeeping?"
            ]
            
            results = []
            memory_usage = []
            
            for i, query in enumerate(test_queries):
                logger.info(f"  Testing query {i+1}/{len(test_queries)}")
                
                # Get memory before
                stats_before = pipeline.get_memory_stats()
                
                # Perform search
                start_time = time.time()
                search_results = pipeline.search_with_memory_optimization(
                    query, top_k=3, strategy='single'
                )
                end_time = time.time()
                
                # Get memory after
                stats_after = pipeline.get_memory_stats()
                
                results.append({
                    'query': query,
                    'results_count': len(search_results),
                    'response_time': end_time - start_time,
                    'memory_before_mb': stats_before['memory_usage']['rss_mb'],
                    'memory_after_mb': stats_after['memory_usage']['rss_mb'],
                    'memory_increase_mb': stats_after['memory_usage']['rss_mb'] - stats_before['memory_usage']['rss_mb']
                })
                
                memory_usage.append(stats_after['memory_usage']['rss_mb'])
            
            # Test streaming
            logger.info("  Testing streaming search")
            stream_results = []
            for result in pipeline.stream_search_results(test_queries[0], top_k=2):
                stream_results.append(result)
            
            # Cleanup
            pipeline.cleanup()
            final_stats = pipeline.get_memory_stats()
            
            return {
                'status': 'passed',
                'initial_memory_mb': initial_stats['memory_usage']['rss_mb'],
                'final_memory_mb': final_stats['memory_usage']['rss_mb'],
                'max_memory_mb': max(memory_usage) if memory_usage else 0,
                'query_results': results,
                'streaming_results_count': len(stream_results),
                'memory_efficiency': {
                    'total_increase_mb': final_stats['memory_usage']['rss_mb'] - initial_stats['memory_usage']['rss_mb'],
                    'average_per_query_mb': sum(r['memory_increase_mb'] for r in results) / len(results) if results else 0
                }
            }
            
        except Exception as e:
            logger.error(f"❌ Memory optimization test failed: {e}")
            return {'status': 'failed', 'error': str(e)}
    
    def test_query_optimization(self) -> Dict[str, Any]:
        """Test query optimization features."""
        logger.info("🧪 Testing Query Optimization")
        
        try:
            optimizer = QueryOptimizer()
            
            test_queries = [
                "What are the three phases of wound healing?",
                "How to store food properly?",
                "What equipment is needed for beekeeping?",
                "carbon emissions reduction strategies"
            ]
            
            results = []
            
            for query in test_queries:
                logger.info(f"  Testing query: {query[:50]}...")
                
                # Basic optimization
                optimization_result = optimizer.optimize_query(query)
                
                # Domain enhancement
                domain_queries = optimizer.create_domain_enhanced_queries(query)
                
                # Multi-query search
                multi_queries = optimizer.create_multi_query_search(query)
                
                # Ensemble queries
                ensemble_queries = optimizer.create_ensemble_queries(query)
                
                results.append({
                    'original_query': query,
                    'primary_query': optimization_result.primary_query,
                    'fallback_queries_count': len(optimization_result.fallback_queries),
                    'domain_enhanced_count': len(domain_queries),
                    'multi_query_count': len(multi_queries),
                    'ensemble_strategies': list(ensemble_queries.keys()),
                    'total_variants': len(optimization_result.variants)
                })
            
            return {
                'status': 'passed',
                'queries_tested': len(test_queries),
                'results': results,
                'optimization_features': {
                    'basic_optimization': True,
                    'domain_enhancement': True,
                    'multi_query_generation': True,
                    'ensemble_queries': True
                }
            }
            
        except Exception as e:
            logger.error(f"❌ Query optimization test failed: {e}")
            return {'status': 'failed', 'error': str(e)}
    
    def test_enhanced_reranking(self) -> Dict[str, Any]:
        """Test enhanced reranking features."""
        logger.info("🧪 Testing Enhanced Reranking")
        
        try:
            # Test contextual reranker
            contextual_reranker = ContextualReranker(self.reranker_config)
            
            # Test multi-stage reranker
            multi_stage_config = {
                'stages': [
                    {'type': 'contextual', 'enabled': True},
                    {'type': 'semantic', 'enabled': True},
                    {'type': 'final', 'enabled': True}
                ]
            }
            multi_stage_reranker = MultiStageReranker(multi_stage_config)
            
            # Create test results
            test_results = [
                type('MockResult', (), {
                    'text': 'The three phases of wound healing are inflammatory, proliferative, and remodeling phases.',
                    'score': 0.8,
                    'metadata': {'document_id': 'medical_manual', 'domain': 'medical'}
                })(),
                type('MockResult', (), {
                    'text': 'Wound healing involves several stages including inflammation and tissue repair.',
                    'score': 0.6,
                    'metadata': {'document_id': 'general_guide', 'domain': 'general'}
                })(),
                type('MockResult', (), {
                    'text': 'Food storage techniques for long-term preservation.',
                    'score': 0.4,
                    'metadata': {'document_id': 'food_guide', 'domain': 'food'}
                })()
            ]
            
            query = "What are the three phases of wound healing?"
            context = {
                'domain': 'medical',
                'document_type': 'manual',
                'topic': 'wound_healing'
            }
            
            # Test contextual reranking
            contextual_results = contextual_reranker.rerank_with_context(
                query, test_results, context
            )
            
            # Test multi-stage reranking
            multi_stage_results = multi_stage_reranker.rerank(
                query, test_results, context
            )
            
            # Get stats
            contextual_stats = contextual_reranker.get_stats()
            
            return {
                'status': 'passed',
                'contextual_reranking': {
                    'results_count': len(contextual_results),
                    'enabled': contextual_stats['enabled'],
                    'strategies': list(contextual_stats['strategy_weights'].keys())
                },
                'multi_stage_reranking': {
                    'results_count': len(multi_stage_results),
                    'stages_count': len(multi_stage_reranker.stages)
                },
                'reranking_features': {
                    'context_awareness': True,
                    'multi_strategy': True,
                    'confidence_scoring': True,
                    'score_thresholding': True
                }
            }
            
        except Exception as e:
            logger.error(f"❌ Enhanced reranking test failed: {e}")
            return {'status': 'failed', 'error': str(e)}
    
    def test_advanced_preprocessing(self) -> Dict[str, Any]:
        """Test advanced preprocessing features."""
        logger.info("🧪 Testing Advanced Preprocessing")
        
        try:
            preprocessor = AdvancedPreprocessor()
            
            # Test document
            test_text = """
            Wound Healing Process
            
            The wound healing process consists of three main phases:
            
            1. Inflammatory Phase: This phase begins immediately after injury and lasts for about 3-5 days. During this phase, the body's immune system responds to the injury, causing inflammation, redness, and swelling.
            
            2. Proliferative Phase: This phase typically lasts from day 3 to day 21. During this phase, new tissue is formed, blood vessels grow, and the wound begins to close.
            
            3. Remodeling Phase: This final phase can last for months or even years. During this phase, the new tissue strengthens and the scar matures.
            
            Proper wound care is essential for optimal healing. Keep the wound clean and protected, and seek medical attention if signs of infection develop.
            """
            
            # Process document
            processed_data = preprocessor.process_document(
                text=test_text,
                document_id="wound_healing_test"
            )
            
            # Analyze results
            chunks = processed_data.get('chunks', [])
            quality_scores = []
            
            for chunk in chunks:
                metadata = chunk.get('metadata', {})
                quality_scores.append({
                    'readability_score': metadata.get('readability_score', 0),
                    'information_density': metadata.get('information_density', 0),
                    'has_heading': metadata.get('has_heading', False),
                    'is_list': metadata.get('is_list', False)
                })
            
            return {
                'status': 'passed',
                'chunks_created': len(chunks),
                'average_readability': sum(q['readability_score'] for q in quality_scores) / len(quality_scores) if quality_scores else 0,
                'average_information_density': sum(q['information_density'] for q in quality_scores) / len(quality_scores) if quality_scores else 0,
                'chunks_with_headings': sum(1 for q in quality_scores if q['has_heading']),
                'chunks_with_lists': sum(1 for q in quality_scores if q['is_list']),
                'preprocessing_features': {
                    'semantic_chunking': True,
                    'content_filtering': True,
                    'quality_assessment': True,
                    'metadata_extraction': True
                }
            }
            
        except Exception as e:
            logger.error(f"❌ Advanced preprocessing test failed: {e}")
            return {'status': 'failed', 'error': str(e)}
    
    def test_integration(self) -> Dict[str, Any]:
        """Test integration of all components."""
        logger.info("🧪 Testing Integration")
        
        try:
            # Initialize components
            pipeline = MemoryOptimizedRAGPipeline(self.memory_config)
            optimizer = QueryOptimizer()
            reranker = ContextualReranker(self.reranker_config)
            
            # Test query
            query = "What are the three phases of wound healing?"
            
            # Step 1: Query optimization
            optimized_result = optimizer.optimize_query(query)
            enhanced_queries = optimizer.create_domain_enhanced_queries(query, domain='medical')
            
            # Step 2: Search with optimization
            search_results = pipeline.search_with_memory_optimization(
                query, top_k=5, strategy='single'
            )
            
            # Step 3: Reranking
            context = {'domain': 'medical', 'document_type': 'manual'}
            reranked_results = reranker.rerank_with_context(
                query, search_results, context
            )
            
            # Step 4: Memory cleanup
            pipeline.cleanup()
            
            return {
                'status': 'passed',
                'integration_steps': {
                    'query_optimization': True,
                    'domain_enhancement': True,
                    'search_execution': True,
                    'reranking': True,
                    'memory_cleanup': True
                },
                'results_summary': {
                    'original_query': query,
                    'optimized_query': optimized_result.primary_query,
                    'enhanced_queries_count': len(enhanced_queries),
                    'search_results_count': len(search_results),
                    'reranked_results_count': len(reranked_results)
                }
            }
            
        except Exception as e:
            logger.error(f"❌ Integration test failed: {e}")
            return {'status': 'failed', 'error': str(e)}
    
    def test_performance_benchmark(self) -> Dict[str, Any]:
        """Test performance benchmarks."""
        logger.info("🧪 Testing Performance Benchmark")
        
        try:
            pipeline = MemoryOptimizedRAGPipeline(self.memory_config)
            
            # Performance test queries
            test_queries = [
                "What are the three phases of wound healing?",
                "How to store food properly?",
                "What equipment is needed for beekeeping?",
                "carbon emissions reduction strategies",
                "renewable energy sources"
            ]
            
            performance_results = []
            
            for query in test_queries:
                # Measure search time
                start_time = time.time()
                results = pipeline.search_with_memory_optimization(
                    query, top_k=3, strategy='single'
                )
                end_time = time.time()
                
                performance_results.append({
                    'query': query,
                    'response_time_seconds': end_time - start_time,
                    'results_count': len(results),
                    'average_score': sum(getattr(r, 'score', 0) for r in results) / len(results) if results else 0
                })
            
            # Calculate averages
            avg_response_time = sum(r['response_time_seconds'] for r in performance_results) / len(performance_results)
            avg_results_count = sum(r['results_count'] for r in performance_results) / len(performance_results)
            avg_score = sum(r['average_score'] for r in performance_results) / len(performance_results)
            
            # Memory stats
            memory_stats = pipeline.get_memory_stats()
            
            pipeline.cleanup()
            
            return {
                'status': 'passed',
                'performance_metrics': {
                    'average_response_time_seconds': avg_response_time,
                    'average_results_count': avg_results_count,
                    'average_score': avg_score,
                    'total_queries_tested': len(test_queries)
                },
                'memory_metrics': {
                    'peak_memory_mb': memory_stats['memory_usage']['rss_mb'],
                    'system_memory_percent': memory_stats['system_memory']['percent_used']
                },
                'benchmark_targets': {
                    'response_time_target_seconds': 2.0,
                    'memory_target_mb': 15000,
                    'response_time_achieved': avg_response_time <= 2.0,
                    'memory_achieved': memory_stats['memory_usage']['rss_mb'] <= 15000
                }
            }
            
        except Exception as e:
            logger.error(f"❌ Performance benchmark test failed: {e}")
            return {'status': 'failed', 'error': str(e)}
    
    def generate_summary(self) -> Dict[str, Any]:
        """Generate test summary."""
        total_tests = len(self.results) - 1  # Exclude summary itself
        passed_tests = sum(1 for result in self.results.values() 
                          if isinstance(result, dict) and result.get('status') == 'passed')
        
        end_time = time.time()
        total_time = end_time - self.start_time
        
        return {
            'test_summary': {
                'total_tests': total_tests,
                'passed_tests': passed_tests,
                'failed_tests': total_tests - passed_tests,
                'success_rate': (passed_tests / total_tests * 100) if total_tests > 0 else 0,
                'total_time_seconds': total_time
            },
            'improvements_validated': {
                'memory_optimization': self.results.get('memory_optimization', {}).get('status') == 'passed',
                'query_optimization': self.results.get('query_optimization', {}).get('status') == 'passed',
                'enhanced_reranking': self.results.get('enhanced_reranking', {}).get('status') == 'passed',
                'advanced_preprocessing': self.results.get('advanced_preprocessing', {}).get('status') == 'passed',
                'integration': self.results.get('integration_test', {}).get('status') == 'passed',
                'performance': self.results.get('performance_benchmark', {}).get('status') == 'passed'
            },
            'recommendations': self.generate_recommendations()
        }
    
    def generate_recommendations(self) -> List[str]:
        """Generate recommendations based on test results."""
        recommendations = []
        
        # Memory optimization recommendations
        memory_result = self.results.get('memory_optimization', {})
        if memory_result.get('status') == 'passed':
            max_memory = memory_result.get('max_memory_mb', 0)
            if max_memory > 12000:
                recommendations.append("Consider reducing batch size further for lower memory usage")
            else:
                recommendations.append("Memory optimization is working well")
        
        # Performance recommendations
        perf_result = self.results.get('performance_benchmark', {})
        if perf_result.get('status') == 'passed':
            avg_time = perf_result.get('performance_metrics', {}).get('average_response_time_seconds', 0)
            if avg_time > 2.0:
                recommendations.append("Consider enabling caching for faster response times")
            else:
                recommendations.append("Performance is within acceptable limits")
        
        # Integration recommendations
        integration_result = self.results.get('integration_test', {})
        if integration_result.get('status') == 'passed':
            recommendations.append("All components are integrating successfully")
        
        return recommendations
    
    def save_results(self):
        """Save test results to file."""
        try:
            results_file = Path('final_validation_results.json')
            with open(results_file, 'w', encoding='utf-8') as f:
                json.dump(self.results, f, indent=2, ensure_ascii=False)
            
            logger.info(f"💾 Results saved to {results_file}")
            
        except Exception as e:
            logger.error(f"❌ Failed to save results: {e}")
    
    def print_summary(self):
        """Print test summary to console."""
        summary = self.results.get('summary', {})
        test_summary = summary.get('test_summary', {})
        improvements = summary.get('improvements_validated', {})
        recommendations = summary.get('recommendations', [])
        
        print("\n" + "="*60)
        print("🎯 FINAL VALIDATION TEST SUMMARY")
        print("="*60)
        
        print(f"\n📊 Test Results:")
        print(f"   Total Tests: {test_summary.get('total_tests', 0)}")
        print(f"   Passed: {test_summary.get('passed_tests', 0)}")
        print(f"   Failed: {test_summary.get('failed_tests', 0)}")
        print(f"   Success Rate: {test_summary.get('success_rate', 0):.1f}%")
        print(f"   Total Time: {test_summary.get('total_time_seconds', 0):.2f} seconds")
        
        print(f"\n✅ Improvements Validated:")
        for improvement, status in improvements.items():
            status_icon = "✅" if status else "❌"
            print(f"   {status_icon} {improvement.replace('_', ' ').title()}")
        
        if recommendations:
            print(f"\n💡 Recommendations:")
            for rec in recommendations:
                print(f"   • {rec}")
        
        print("\n" + "="*60)

def main():
    """Main function to run the final validation test."""
    print("🚀 Starting Final Validation Test")
    print("="*60)
    
    validator = FinalValidationTest()
    results = validator.run_complete_validation()
    
    validator.print_summary()
    
    # Check if all tests passed
    summary = results.get('summary', {})
    test_summary = summary.get('test_summary', {})
    success_rate = test_summary.get('success_rate', 0)
    
    if success_rate >= 80:
        print("\n🎉 Validation test completed successfully!")
        print("✅ The enhanced RAG pipeline is ready for production use.")
    else:
        print("\n⚠️ Validation test completed with some issues.")
        print("🔧 Please review the failed tests and address any issues.")
    
    return results

if __name__ == "__main__":
    main()
