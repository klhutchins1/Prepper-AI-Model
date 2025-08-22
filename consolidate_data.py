#!/usr/bin/env python3
"""
Data Consolidation Script
=========================

This script consolidates all Process-Books data into the main data directory
and updates the Process-Books app to use the centralized location.

Usage:
    python consolidate_data.py
"""

import os
import shutil
import json
import logging
from pathlib import Path
from typing import List, Dict, Any
import sys

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data_consolidation.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class DataConsolidator:
    """Handles data consolidation from Process-Books to main data directory."""
    
    def __init__(self):
        self.project_root = Path(__file__).parent
        self.process_books_dir = self.project_root / "Process-Books"
        self.main_data_dir = self.project_root / "data"
        
        # New unified structure
        self.unified_docs_dir = self.main_data_dir / "documents"
        
        logger.info(f"Project root: {self.project_root}")
        logger.info(f"Process-Books directory: {self.process_books_dir}")
        logger.info(f"Main data directory: {self.main_data_dir}")
    
    def create_backup(self) -> bool:
        """Create backup of current data before migration."""
        try:
            backup_dir = self.project_root / "data_backup"
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
            
            logger.info("Creating backup of current data...")
            
            # Backup Process-Books data
            if (self.process_books_dir / "data").exists():
                shutil.copytree(
                    self.process_books_dir / "data",
                    backup_dir / "Process-Books_data"
                )
            
            # Backup main data directory
            if self.main_data_dir.exists():
                shutil.copytree(
                    self.main_data_dir,
                    backup_dir / "main_data"
                )
            
            logger.info(f"Backup created at: {backup_dir}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to create backup: {e}")
            return False
    
    def create_unified_structure(self) -> bool:
        """Create the new unified directory structure."""
        try:
            logger.info("Creating unified directory structure...")
            
            # Create new document directories
            directories = [
                self.unified_docs_dir / "raw",
                self.unified_docs_dir / "processed",
                self.unified_docs_dir / "enhanced",
                self.unified_docs_dir / "rag_ready",
                self.unified_docs_dir / "cleaned"
            ]
            
            for directory in directories:
                directory.mkdir(parents=True, exist_ok=True)
                logger.info(f"Created directory: {directory}")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to create unified structure: {e}")
            return False
    
    def move_process_books_data(self) -> bool:
        """Move Process-Books data to unified structure."""
        try:
            logger.info("Moving Process-Books data...")
            
            process_books_data = self.process_books_dir / "data"
            if not process_books_data.exists():
                logger.warning("Process-Books data directory not found")
                return True
            
            # Define source and destination mappings
            mappings = [
                (process_books_data / "raw", self.unified_docs_dir / "raw"),
                (process_books_data / "processed", self.unified_docs_dir / "processed"),
                (process_books_data / "enhanced", self.unified_docs_dir / "enhanced"),
                (process_books_data / "rag_ready", self.unified_docs_dir / "rag_ready"),
                (process_books_data / "cleaned_rag_ready", self.unified_docs_dir / "cleaned")
            ]
            
            for source, dest in mappings:
                if source.exists():
                    logger.info(f"Moving {source} to {dest}")
                    
                    # Move files
                    for item in source.iterdir():
                        if item.is_file():
                            shutil.move(str(item), str(dest / item.name))
                        elif item.is_dir():
                            shutil.move(str(item), str(dest / item.name))
                    
                    logger.info(f"Moved {len(list(source.iterdir()))} items from {source}")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to move Process-Books data: {e}")
            return False
    
    def merge_existing_data(self) -> bool:
        """Merge existing main data directory into unified structure."""
        try:
            logger.info("Merging existing main data...")
            
            # Define source and destination mappings
            mappings = [
                (self.main_data_dir / "input", self.unified_docs_dir / "raw"),
                (self.main_data_dir / "processed", self.unified_docs_dir / "processed"),
                (self.main_data_dir / "enhanced_backup", self.unified_docs_dir / "enhanced"),
                (self.main_data_dir / "rag_ready", self.unified_docs_dir / "rag_ready")
            ]
            
            for source, dest in mappings:
                if source.exists():
                    logger.info(f"Merging {source} into {dest}")
                    
                    # Move files
                    for item in source.iterdir():
                        if item.is_file():
                            shutil.move(str(item), str(dest / item.name))
                        elif item.is_dir():
                            shutil.move(str(item), str(dest / item.name))
                    
                    logger.info(f"Merged {len(list(source.iterdir()))} items from {source}")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to merge existing data: {e}")
            return False
    
    def cleanup_duplicate_directories(self) -> bool:
        """Remove duplicate directories after migration."""
        try:
            logger.info("Cleaning up duplicate directories...")
            
            # Directories to remove
            directories_to_remove = [
                self.main_data_dir / "input",
                self.main_data_dir / "enhanced_backup",
                self.process_books_dir / "data"
            ]
            
            for directory in directories_to_remove:
                if directory.exists():
                    shutil.rmtree(directory)
                    logger.info(f"Removed directory: {directory}")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to cleanup duplicate directories: {e}")
            return False
    
    def update_process_books_config(self) -> bool:
        """Update Process-Books configuration to use new paths."""
        try:
            logger.info("Updating Process-Books configuration...")
            
            config_file = self.process_books_dir / "config" / "default_config.json"
            if not config_file.exists():
                logger.warning(f"Config file not found: {config_file}")
                return False
            
            # Read current config
            with open(config_file, 'r') as f:
                config = json.load(f)
            
            # Update paths to use centralized data directory
            config['input_dir'] = "../data/documents/raw"
            config['output_dir'] = "../data/documents/processed"
            config['metadata_dir'] = "../data/metadata"
            config['enhanced_dir'] = "../data/documents/enhanced"
            config['rag_ready_dir'] = "../data/documents/rag_ready"
            config['cleaned_dir'] = "../data/documents/cleaned"
            
            # Write updated config
            with open(config_file, 'w') as f:
                json.dump(config, f, indent=2)
            
            logger.info(f"Updated Process-Books config: {config_file}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to update Process-Books config: {e}")
            return False
    
    def update_rag_config(self) -> bool:
        """Update RAG Pipeline configuration to use new paths."""
        try:
            logger.info("Updating RAG Pipeline configuration...")
            
            # Update main RAG config
            rag_config_file = self.main_data_dir.parent / "core" / "config" / "rag_config.json"
            if rag_config_file.exists():
                with open(rag_config_file, 'r') as f:
                    config = json.load(f)
                
                # Update processing paths
                if 'processing' not in config:
                    config['processing'] = {}
                
                config['processing']['input_directory'] = "data/documents/rag_ready"
                config['processing']['output_directory'] = "data/documents/processed"
                config['processing']['supported_formats'] = [
                    "_processed.txt",
                    "_RAG_READY.txt",
                    "_text.txt",
                    ".json"
                ]
                
                with open(rag_config_file, 'w') as f:
                    json.dump(config, f, indent=2)
                
                logger.info(f"Updated RAG config: {rag_config_file}")
            
            # Update RAG-Pipeline config
            rag_pipeline_config = self.main_data_dir.parent / "RAG-Pipeline" / "config" / "rag_config.json"
            if rag_pipeline_config.exists():
                with open(rag_pipeline_config, 'r') as f:
                    config = json.load(f)
                
                if 'processing' not in config:
                    config['processing'] = {}
                
                config['processing']['input_directory'] = "../data/documents/rag_ready"
                config['processing']['output_directory'] = "../data/documents/processed"
                
                with open(rag_pipeline_config, 'w') as f:
                    json.dump(config, f, indent=2)
                
                logger.info(f"Updated RAG-Pipeline config: {rag_pipeline_config}")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to update RAG config: {e}")
            return False
    
    def validate_migration(self) -> bool:
        """Validate that the migration was successful."""
        try:
            logger.info("Validating migration...")
            
            # Check that new directories exist
            required_dirs = [
                self.unified_docs_dir / "raw",
                self.unified_docs_dir / "processed",
                self.unified_docs_dir / "enhanced",
                self.unified_docs_dir / "rag_ready",
                self.unified_docs_dir / "cleaned"
            ]
            
            for directory in required_dirs:
                if not directory.exists():
                    logger.error(f"Required directory missing: {directory}")
                    return False
            
            # Check that data was moved
            total_files = 0
            for directory in required_dirs:
                file_count = len(list(directory.glob("*")))
                total_files += file_count
                logger.info(f"Files in {directory.name}: {file_count}")
            
            logger.info(f"Total files migrated: {total_files}")
            
            if total_files == 0:
                logger.warning("No files found in migrated directories")
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to validate migration: {e}")
            return False
    
    def run_consolidation(self) -> bool:
        """Run the complete data consolidation process."""
        try:
            logger.info("Starting data consolidation process...")
            
            # Step 1: Create backup
            if not self.create_backup():
                logger.error("Backup creation failed")
                return False
            
            # Step 2: Create unified structure
            if not self.create_unified_structure():
                logger.error("Failed to create unified structure")
                return False
            
            # Step 3: Move Process-Books data
            if not self.move_process_books_data():
                logger.error("Failed to move Process-Books data")
                return False
            
            # Step 4: Merge existing data
            if not self.merge_existing_data():
                logger.error("Failed to merge existing data")
                return False
            
            # Step 5: Cleanup duplicates
            if not self.cleanup_duplicate_directories():
                logger.error("Failed to cleanup duplicate directories")
                return False
            
            # Step 6: Update configurations
            if not self.update_process_books_config():
                logger.error("Failed to update Process-Books config")
                return False
            
            if not self.update_rag_config():
                logger.error("Failed to update RAG config")
                return False
            
            # Step 7: Validate migration
            if not self.validate_migration():
                logger.error("Migration validation failed")
                return False
            
            logger.info("Data consolidation completed successfully!")
            return True
            
        except Exception as e:
            logger.error(f"Data consolidation failed: {e}")
            return False

def main():
    """Main function to run data consolidation."""
    consolidator = DataConsolidator()
    
    print("🧹 Data Consolidation Tool")
    print("=" * 50)
    print("This will consolidate all Process-Books data into the main data directory.")
    print("A backup will be created before proceeding.")
    print()
    
    response = input("Do you want to proceed? (y/N): ").strip().lower()
    if response not in ['y', 'yes']:
        print("Consolidation cancelled.")
        return
    
    success = consolidator.run_consolidation()
    
    if success:
        print("\n✅ Data consolidation completed successfully!")
        print("\nNew data structure:")
        print("data/")
        print("├── documents/")
        print("│   ├── raw/          # Raw input documents")
        print("│   ├── processed/    # Basic processed documents")
        print("│   ├── enhanced/     # Enhanced processed documents")
        print("│   ├── rag_ready/    # RAG-ready documents")
        print("│   └── cleaned/      # Cleaned documents")
        print("├── models/           # AI models")
        print("├── vectorstore/      # Vector store data")
        print("├── cache/            # Cache files")
        print("└── ...")
        print("\nAll configurations have been updated to use the new structure.")
    else:
        print("\n❌ Data consolidation failed!")
        print("Check the log file 'data_consolidation.log' for details.")

if __name__ == "__main__":
    main()
