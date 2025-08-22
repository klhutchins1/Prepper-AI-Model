#!/usr/bin/env python3
"""
Test Integrated Pipeline with RAG Cleaning

This script demonstrates the complete integrated pipeline:
1. Document processing
2. Quorum decision making  
3. RAG data cleaning
4. RAG index building
"""

import sys
import subprocess
import time
from pathlib import Path

def run_command(cmd, description):
    """Run a command and return success status."""
    print(f"\n{'='*60}")
    print(f"🔄 {description}")
    print(f"{'='*60}")
    print(f"Command: {cmd}")
    print()
    
    start_time = time.time()
    try:
        result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
        end_time = time.time()
        
        print(f"✅ {description} completed successfully!")
        print(f"⏱️ Time taken: {end_time - start_time:.2f} seconds")
        
        # Print output if any
        if result.stdout:
            print("\nOutput:")
            print(result.stdout)
        
        return True
        
    except subprocess.CalledProcessError as e:
        end_time = time.time()
        print(f"❌ {description} failed!")
        print(f"⏱️ Time taken: {end_time - start_time:.2f} seconds")
        print(f"Error: {e}")
        
        if e.stdout:
            print("\nStdout:")
            print(e.stdout)
        if e.stderr:
            print("\nStderr:")
            print(e.stderr)
        
        return False

def main():
    """Test the complete integrated pipeline."""
    print("🚀 Testing Integrated Pipeline with RAG Cleaning")
    print("=" * 60)
    print("This test will demonstrate:")
    print("1. Document processing with extraction")
    print("2. Quorum decision making")
    print("3. RAG data cleaning and optimization")
    print("4. RAG index building")
    print("=" * 60)
    
    # Check if we're in the right directory
    if not Path("src/main.py").exists():
        print("❌ Please run this script from the Process-Books directory")
        return False
    
    # Step 1: Run document processing with RAG cleaning enabled
    print("\n📋 Step 1: Document Processing with RAG Cleaning")
    success = run_command(
        "python src/main.py --input-dir data/raw --recursive",
        "Document Processing with Integrated RAG Cleaning"
    )
    
    if not success:
        print("❌ Document processing failed. Stopping test.")
        return False
    
    # Step 2: Build RAG index (will automatically use cleaned data)
    print("\n📋 Step 2: Building RAG Index")
    success = run_command(
        "cd ../RAG-Pipeline && python build_rag_index.py",
        "RAG Index Building"
    )
    
    if not success:
        print("❌ RAG index building failed. Stopping test.")
        return False
    
    # Step 3: Test the GGUF + RAG system
    print("\n📋 Step 3: Testing GGUF + RAG System")
    success = run_command(
        "python query_with_gguf.py --test",
        "GGUF + RAG System Test"
    )
    
    if not success:
        print("❌ GGUF + RAG test failed.")
        return False
    
    # Summary
    print("\n" + "="*60)
    print("🎉 INTEGRATED PIPELINE TEST COMPLETE!")
    print("="*60)
    print("✅ All stages completed successfully:")
    print("   • Document processing with extraction")
    print("   • Quorum decision making")
    print("   • RAG data cleaning and optimization")
    print("   • RAG index building")
    print("   • GGUF + RAG system testing")
    print()
    print("🎯 Your system is now ready for emergency preparedness queries!")
    print("💡 You can now run: python query_with_gguf.py")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)





