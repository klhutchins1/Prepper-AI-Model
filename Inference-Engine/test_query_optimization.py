#!/usr/bin/env python3
"""
Simple Query Optimization Test

This module provides a basic test for the query optimization functionality.
It tests the query optimization with sample queries and reports the results.
"""

import logging
import sys
from pathlib import Path

# Add current directory to path for imports
sys.path.append(str(Path(__file__).parent))

from query_optimization import QueryOptimizer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_query_optimization():
    """Test query optimization with sample queries."""
    logger.info("🧪 Testing Query Optimization")
    logger.info("=" * 50)
    
    try:
        # Initialize query optimizer
        optimizer = QueryOptimizer()
        logger.info("✅ QueryOptimizer initialized successfully")
        
        # Test queries
        test_queries = [
            "wound healing phases",
            "beekeeping equipment",
            "food storage mistakes",
            "carbon emissions reduction",
            "renewable energy sources"
        ]
        
        logger.info(f"📝 Testing {len(test_queries)} sample queries...")
        
        results = []
        for i, query in enumerate(test_queries, 1):
            try:
                logger.info(f"🔍 Testing query {i}: '{query}'")
                
                # Optimize the query
                result = optimizer.optimize_query(query)
                
                # Log results
                logger.info(f"  ✅ Primary query: {result.primary_query}")
                logger.info(f"  📋 Fallback queries: {len(result.fallback_queries)}")
                logger.info(f"  🎯 Variants: {len(result.variants)}")
                
                results.append({
                    'original': query,
                    'primary': result.primary_query,
                    'fallbacks': result.fallback_queries,
                    'variants': len(result.variants)
                })
                
            except Exception as e:
                logger.error(f"  ❌ Error testing query '{query}': {e}")
                continue
        
        # Summary
        successful_tests = len(results)
        logger.info(f"\n📊 Test Summary:")
        logger.info(f"  ✅ Successful tests: {successful_tests}/{len(test_queries)}")
        logger.info(f"  🎯 Average variants per query: {sum(r['variants'] for r in results) / len(results) if results else 0:.1f}")
        
        if successful_tests == len(test_queries):
            logger.info("🎉 All query optimization tests passed!")
            return True
        else:
            logger.warning(f"⚠️ {len(test_queries) - successful_tests} tests failed")
            return False
            
    except Exception as e:
        logger.error(f"❌ Query optimization test failed: {e}")
        return False

def test_basic_functionality():
    """Test basic query optimization functionality."""
    logger.info("🔧 Testing Basic Functionality")
    logger.info("=" * 50)
    
    try:
        # Test simple query
        optimizer = QueryOptimizer()
        query = "survival techniques"
        
        result = optimizer.optimize_query(query)
        
        # Basic validation
        assert result.original_query == query
        assert result.primary_query is not None
        assert len(result.variants) > 0
        
        logger.info("✅ Basic functionality test passed")
        return True
        
    except Exception as e:
        logger.error(f"❌ Basic functionality test failed: {e}")
        return False

if __name__ == "__main__":
    """Run tests when executed directly."""
    logger.info("🚀 Starting Query Optimization Tests")
    
    # Run basic functionality test
    basic_success = test_basic_functionality()
    
    # Run comprehensive test
    comprehensive_success = test_query_optimization()
    
    # Overall result
    if basic_success and comprehensive_success:
        logger.info("🎉 All tests completed successfully!")
        sys.exit(0)
    else:
        logger.error("❌ Some tests failed!")
        sys.exit(1)




