#!/usr/bin/env python3
"""
Simple search runner that prints a clear summary and writes JSONL.
Usage:
  python simple_search.py --query "your question" [--top-k 3] [--strategy single|multi|ensemble]
"""

import sys
import os
import json
import argparse
from pathlib import Path

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'RAG-Pipeline', 'src'))

from enhanced_rag_pipeline import EnhancedRAGPipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--query', required=True)
    parser.add_argument('--top-k', type=int, default=3)
    parser.add_argument('--strategy', choices=['single','multi_query','ensemble'], default='single')
    parser.add_argument('--out', default='search_results.jsonl')
    args = parser.parse_args()

    pipeline = EnhancedRAGPipeline()
    results = pipeline.search_with_optimization(args.query, top_k=args.top_k, strategy=args.strategy)

    print("\nINPUT")
    print(f"- query: {args.query}")
    print(f"- strategy: {args.strategy}")
    print(f"- top_k: {args.top_k}")

    print("\nOUTPUT")
    for i, r in enumerate(results, 1):
        source = r.metadata.get('document_id', 'unknown')
        snippet = r.text[:200].replace('\n',' ')
        print(f"[{i}] {source} | score={getattr(r,'score',0):.3f}")
        print(f"    {snippet}...")

    with open(args.out, 'a', encoding='utf-8') as f:
        for r in results:
            rec = {
                'query': args.query,
                'strategy': args.strategy,
                'score': getattr(r, 'score', 0.0),
                'document_id': r.metadata.get('document_id', 'unknown'),
                'chunk_id': getattr(r, 'chunk_id', None),
                'text': r.text,
                'metadata': r.metadata,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\nSaved {len(results)} results to {args.out}")

if __name__ == '__main__':
    main()






