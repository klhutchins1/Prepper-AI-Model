#!/usr/bin/env python3
"""
File Inventory and Cleanup Manager

This script provides a comprehensive inventory of all files in the Inference-Engine
directory, categorizing them by purpose and helping with cleanup decisions.
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Any
from datetime import datetime

class FileInventory:
    """Manages file inventory and cleanup decisions."""
    
    def __init__(self):
        """Initialize the file inventory manager."""
        self.base_dir = Path(__file__).parent
        self.inventory_file = self.base_dir / "file_inventory.json"
        self.categories = {
            'core_modules': {
                'description': 'Essential modules for the enhanced RAG pipeline',
                'files': [
                    'advanced_preprocessing.py',
                    'enhanced_rag_pipeline.py',
                    'query_optimization.py',
                    'master_pipeline.py'
                ]
            },
            'testing': {
                'description': 'Test scripts for validation and debugging',
                'files': [
                    'test_query_optimization.py'
                ]
            },
            'temporary': {
                'description': 'Temporary test files that can be cleaned up',
                'files': [
                    'test_rag_build.py',
                    'quick_test.py',
                    'test_specific.py',
                    'test_enhanced_retrieval.py',
                    'test_advanced_retrieval.py',
                    'simple_query_test.py',
                    'test_ensemble_fix.py',
                    'fix_processed_text.py',
                    'apply_advanced_preprocessing.py',
                    'disable_cache_fix.py'
                ]
            },
            'utilities': {
                'description': 'Utility scripts and configuration files',
                'files': [
                    'run_pipeline.bat',
                    'file_inventory.py',
                    'check_prerequisites.py'
                ]
            },
            'documentation': {
                'description': 'Generated documentation',
                'files': [
                    'docs/README.md',
                    'docs/PIPELINE.md',
                    'docs/USAGE.md'
                ]
            },
            'logs': {
                'description': 'Log files from pipeline execution',
                'files': [
                    'master_pipeline.log'
                ]
            }
        }
    
    def scan_directory(self) -> Dict[str, Any]:
        """Scan the directory and categorize all files."""
        print("🔍 Scanning directory for files...")
        
        inventory = {
            'scan_timestamp': datetime.now().isoformat(),
            'base_directory': str(self.base_dir),
            'categories': {},
            'unclassified_files': [],
            'missing_files': [],
            'extra_files': []
        }
        
        # Get all files in directory
        all_files = []
        for file_path in self.base_dir.rglob('*'):
            if file_path.is_file() and not file_path.name.startswith('.'):
                relative_path = file_path.relative_to(self.base_dir)
                all_files.append(str(relative_path))
        
        # Categorize files
        categorized_files = set()
        
        for category, info in self.categories.items():
            inventory['categories'][category] = {
                'description': info['description'],
                'expected_files': info['files'],
                'found_files': [],
                'missing_files': []
            }
            
            for expected_file in info['files']:
                if expected_file in all_files:
                    inventory['categories'][category]['found_files'].append(expected_file)
                    categorized_files.add(expected_file)
                else:
                    inventory['categories'][category]['missing_files'].append(expected_file)
        
        # Find unclassified files
        for file_path in all_files:
            if file_path not in categorized_files:
                inventory['unclassified_files'].append(file_path)
        
        # Find extra files (files that exist but aren't expected)
        for category, info in self.categories.items():
            for file_path in all_files:
                if file_path in inventory['categories'][category]['found_files']:
                    if file_path not in info['files']:
                        inventory['extra_files'].append(file_path)
        
        return inventory
    
    def save_inventory(self, inventory: Dict[str, Any]) -> None:
        """Save the inventory to a JSON file."""
        with open(self.inventory_file, 'w', encoding='utf-8') as f:
            json.dump(inventory, f, indent=2, ensure_ascii=False)
        print(f"💾 Inventory saved to: {self.inventory_file}")
    
    def load_inventory(self) -> Dict[str, Any]:
        """Load the inventory from JSON file."""
        if self.inventory_file.exists():
            with open(self.inventory_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}
    
    def print_inventory(self, inventory: Dict[str, Any]) -> None:
        """Print a formatted inventory report."""
        print("\n" + "="*80)
        print("📋 FILE INVENTORY REPORT")
        print("="*80)
        print(f"Scan timestamp: {inventory.get('scan_timestamp', 'Unknown')}")
        print(f"Base directory: {inventory.get('base_directory', 'Unknown')}")
        print()
        
        # Print categories
        for category, info in inventory.get('categories', {}).items():
            print(f"📁 {category.upper()}")
            print(f"   Description: {info['description']}")
            
            if info['found_files']:
                print(f"   ✅ Found ({len(info['found_files'])}):")
                for file_path in info['found_files']:
                    print(f"      - {file_path}")
            
            if info['missing_files']:
                print(f"   ❌ Missing ({len(info['missing_files'])}):")
                for file_path in info['missing_files']:
                    print(f"      - {file_path}")
            
            print()
        
        # Print unclassified files
        unclassified = inventory.get('unclassified_files', [])
        if unclassified:
            print(f"❓ UNCLASSIFIED FILES ({len(unclassified)}):")
            for file_path in unclassified:
                print(f"   - {file_path}")
            print()
        
        # Print extra files
        extra = inventory.get('extra_files', [])
        if extra:
            print(f"⚠️  EXTRA FILES ({len(extra)}):")
            for file_path in extra:
                print(f"   - {file_path}")
            print()
    
    def get_cleanup_recommendations(self, inventory: Dict[str, Any]) -> Dict[str, Any]:
        """Get cleanup recommendations based on the inventory."""
        recommendations = {
            'safe_to_delete': [],
            'review_before_delete': [],
            'keep': [],
            'warnings': []
        }
        
        # Check temporary files
        temp_category = inventory.get('categories', {}).get('temporary', {})
        found_temp_files = temp_category.get('found_files', [])
        
        for temp_file in found_temp_files:
            file_path = self.base_dir / temp_file
            if file_path.exists():
                # Check if file is recent (less than 1 day old)
                import time
                file_age = time.time() - file_path.stat().st_mtime
                if file_age < 86400:  # 1 day in seconds
                    recommendations['review_before_delete'].append({
                        'file': temp_file,
                        'reason': 'Recent temporary file - review before deletion'
                    })
                else:
                    recommendations['safe_to_delete'].append({
                        'file': temp_file,
                        'reason': 'Old temporary file - safe to delete'
                    })
        
        # Check for large log files
        log_category = inventory.get('categories', {}).get('logs', {})
        found_log_files = log_category.get('found_files', [])
        
        for log_file in found_log_files:
            file_path = self.base_dir / log_file
            if file_path.exists():
                file_size = file_path.stat().st_size
                if file_size > 10 * 1024 * 1024:  # 10MB
                    recommendations['warnings'].append({
                        'file': log_file,
                        'reason': f'Large log file ({file_size / 1024 / 1024:.1f}MB) - consider rotation'
                    })
        
        # Check for unclassified files
        unclassified = inventory.get('unclassified_files', [])
        for file_path in unclassified:
            if file_path.endswith('.py') or file_path.endswith('.bat'):
                recommendations['review_before_delete'].append({
                    'file': file_path,
                    'reason': 'Unclassified script file - review before deletion'
                })
            else:
                recommendations['safe_to_delete'].append({
                    'file': file_path,
                    'reason': 'Unclassified non-script file - likely safe to delete'
                })
        
        return recommendations
    
    def print_cleanup_recommendations(self, recommendations: Dict[str, Any]) -> None:
        """Print cleanup recommendations."""
        print("\n" + "="*80)
        print("🧹 CLEANUP RECOMMENDATIONS")
        print("="*80)
        
        # Safe to delete
        safe_to_delete = recommendations.get('safe_to_delete', [])
        if safe_to_delete:
            print(f"\n✅ SAFE TO DELETE ({len(safe_to_delete)}):")
            for item in safe_to_delete:
                print(f"   - {item['file']}")
                print(f"     Reason: {item['reason']}")
        else:
            print("\n✅ No files are safe to delete automatically")
        
        # Review before delete
        review_before_delete = recommendations.get('review_before_delete', [])
        if review_before_delete:
            print(f"\n⚠️  REVIEW BEFORE DELETE ({len(review_before_delete)}):")
            for item in review_before_delete:
                print(f"   - {item['file']}")
                print(f"     Reason: {item['reason']}")
        
        # Warnings
        warnings = recommendations.get('warnings', [])
        if warnings:
            print(f"\n⚠️  WARNINGS ({len(warnings)}):")
            for item in warnings:
                print(f"   - {item['file']}")
                print(f"     Reason: {item['reason']}")
        
        print("\n" + "="*80)
    
    def interactive_cleanup(self, recommendations: Dict[str, Any]) -> None:
        """Perform interactive cleanup based on recommendations."""
        print("\n🧹 INTERACTIVE CLEANUP")
        print("="*80)
        
        safe_to_delete = recommendations.get('safe_to_delete', [])
        review_before_delete = recommendations.get('review_before_delete', [])
        
        if not safe_to_delete and not review_before_delete:
            print("✅ No files recommended for cleanup!")
            return
        
        # Handle safe to delete files
        if safe_to_delete:
            print(f"\n📋 Files safe to delete ({len(safe_to_delete)}):")
            for i, item in enumerate(safe_to_delete, 1):
                print(f"   {i}. {item['file']} - {item['reason']}")
            
            response = input(f"\nDelete all {len(safe_to_delete)} safe files? (y/N): ").strip().lower()
            if response == 'y':
                deleted_count = 0
                for item in safe_to_delete:
                    file_path = self.base_dir / item['file']
                    try:
                        file_path.unlink()
                        print(f"   ✅ Deleted: {item['file']}")
                        deleted_count += 1
                    except Exception as e:
                        print(f"   ❌ Failed to delete {item['file']}: {e}")
                
                print(f"\n✅ Deleted {deleted_count}/{len(safe_to_delete)} files")
        
        # Handle review before delete files
        if review_before_delete:
            print(f"\n📋 Files to review before deletion ({len(review_before_delete)}):")
            for i, item in enumerate(review_before_delete, 1):
                print(f"   {i}. {item['file']} - {item['reason']}")
            
            response = input(f"\nReview and delete these {len(review_before_delete)} files? (y/N): ").strip().lower()
            if response == 'y':
                for item in review_before_delete:
                    file_path = self.base_dir / item['file']
                    response = input(f"Delete {item['file']}? (y/N): ").strip().lower()
                    if response == 'y':
                        try:
                            file_path.unlink()
                            print(f"   ✅ Deleted: {item['file']}")
                        except Exception as e:
                            print(f"   ❌ Failed to delete {item['file']}: {e}")
                    else:
                        print(f"   ⏭️ Skipped: {item['file']}")

def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="File Inventory and Cleanup Manager")
    parser.add_argument("--scan", action="store_true", help="Scan directory and create inventory")
    parser.add_argument("--report", action="store_true", help="Print inventory report")
    parser.add_argument("--cleanup", action="store_true", help="Interactive cleanup")
    parser.add_argument("--all", action="store_true", help="Scan, report, and cleanup")
    
    args = parser.parse_args()
    
    inventory_manager = FileInventory()
    
    if args.all or args.scan:
        print("🔍 Scanning directory...")
        inventory = inventory_manager.scan_directory()
        inventory_manager.save_inventory(inventory)
    
    if args.all or args.report:
        inventory = inventory_manager.load_inventory()
        if inventory:
            inventory_manager.print_inventory(inventory)
            recommendations = inventory_manager.get_cleanup_recommendations(inventory)
            inventory_manager.print_cleanup_recommendations(recommendations)
        else:
            print("❌ No inventory found. Run with --scan first.")
            return
    
    if args.all or args.cleanup:
        inventory = inventory_manager.load_inventory()
        if inventory:
            recommendations = inventory_manager.get_cleanup_recommendations(inventory)
            inventory_manager.interactive_cleanup(recommendations)
        else:
            print("❌ No inventory found. Run with --scan first.")
            return
    
    if not any([args.scan, args.report, args.cleanup, args.all]):
        print("Usage: python file_inventory.py [--scan|--report|--cleanup|--all]")
        print("  --scan    Scan directory and create inventory")
        print("  --report  Print inventory report")
        print("  --cleanup Interactive cleanup")
        print("  --all     Scan, report, and cleanup")

if __name__ == "__main__":
    main()
