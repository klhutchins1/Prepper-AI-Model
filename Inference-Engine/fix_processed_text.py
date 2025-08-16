#!/usr/bin/env python3
"""
Fix Processed Text Files - Add Proper Structure and Paragraph Breaks

This utility fixes the processed text files by:
- Adding proper paragraph breaks
- Restoring chapter/section structure
- Improving sentence formatting
- Making content suitable for RAG chunking
"""

import sys
import os
import re
import json
from pathlib import Path
from typing import List, Dict, Any

def fix_text_structure(text: str) -> str:
    """
    Fix the structure of processed text by adding proper breaks and formatting.
    
    Args:
        text: Raw text content
        
    Returns:
        Properly structured text
    """
    # Step 1: Add line breaks after sentences
    # Look for sentence endings followed by capital letters
    text = re.sub(r'([.!?])\s+([A-Z])', r'\1\n\n\2', text)
    
    # Step 2: Add paragraph breaks for chapter/section headers
    # Look for common header patterns
    header_patterns = [
        r'CHAPTER\s+\d+',
        r'SECTION\s+\d+',
        r'^\s*[A-Z][A-Z\s]{3,}$',  # All caps lines
        r'^\s*\d+\.\s+[A-Z]',      # Numbered sections
        r'^\s*[A-Z][a-z]+:\s*$',   # Labels ending with colon
    ]
    
    for pattern in header_patterns:
        text = re.sub(pattern, r'\n\n\g<0>\n\n', text, flags=re.MULTILINE)
    
    # Step 3: Add breaks for lists and bullet points
    text = re.sub(r'^\s*[•\-\*]\s+', r'\n\n• ', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*\d+\.\s+', r'\n\n\g<0>', text, flags=re.MULTILINE)
    
    # Step 4: Add breaks for table of contents
    if 'TABLE OF CONTENTS' in text or 'CONTENTS' in text:
        text = re.sub(r'([A-Z][A-Z\s]+)\s+\.+\s+(\d+)', r'\1\n\n\2', text)
    
    # Step 5: Clean up excessive whitespace
    text = re.sub(r'\n{3,}', '\n\n', text)  # Max 2 consecutive line breaks
    text = re.sub(r' +', ' ', text)  # Single spaces only
    
    # Step 6: Add breaks for figure references
    text = re.sub(r'FIGURE\s+(\d+)', r'\n\nFIGURE \1\n\n', text)
    
    # Step 7: Add breaks for references and citations
    text = re.sub(r'REFERENCES?\s*$', r'\n\nREFERENCES\n\n', text, flags=re.MULTILINE)
    text = re.sub(r'BIBLIOGRAPHY\s*$', r'\n\nBIBLIOGRAPHY\n\n', text, flags=re.MULTILINE)
    
    return text.strip()

def fix_wound_closure_manual(text: str) -> str:
    """
    Special handling for the Wound Closure Manual.
    """
    # Add breaks for specific medical content
    text = re.sub(r'([A-Z][A-Z\s]{3,})\s*$', r'\n\n\1\n\n', text, flags=re.MULTILINE)
    
    # Add breaks for medical procedures
    text = re.sub(r'([A-Z][a-z]+)\s+(PROCEDURE|TECHNIQUE|METHOD)', r'\n\n\1 \2\n\n', text)
    
    # Add breaks for suture types
    text = re.sub(r'([A-Z][A-Z\s]+SUTURE)', r'\n\n\1\n\n', text)
    
    return text

def fix_beekeeping_manual(text: str) -> str:
    """
    Special handling for the Beekeeping manual.
    """
    # Add breaks for 4-H project sections
    text = re.sub(r'(\d+–H\s+[A-Z\s]+)', r'\n\n\1\n\n', text)
    
    # Add breaks for equipment lists
    text = re.sub(r'(EQUIPMENT|TOOLS|SUPPLIES)', r'\n\n\1\n\n', text)
    
    return text

def fix_zero_carbon_manual(text: str) -> str:
    """
    Special handling for the Zero Carbon Britain manual.
    """
    # Add breaks for policy sections
    text = re.sub(r'([A-Z][A-Z\s]{3,}POLICY)', r'\n\n\1\n\n', text)
    
    # Add breaks for recommendations
    text = re.sub(r'(RECOMMENDATION\s+\d+)', r'\n\n\1\n\n', text)
    
    return text

def process_text_file(input_file: Path, output_file: Path, doc_type: str = None):
    """
    Process a single text file to add proper structure.
    
    Args:
        input_file: Path to input text file
        output_file: Path to output text file
        doc_type: Type of document for special handling
    """
    print(f"Processing: {input_file.name}")
    
    try:
        # Read the original content
        with open(input_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        print(f"  Original: {len(content):,} characters, {len(content.splitlines())} lines")
        
        # Apply general fixes
        fixed_content = fix_text_structure(content)
        
        # Apply document-specific fixes
        if doc_type == "wound_closure":
            fixed_content = fix_wound_closure_manual(fixed_content)
        elif doc_type == "beekeeping":
            fixed_content = fix_beekeeping_manual(fixed_content)
        elif doc_type == "zero_carbon":
            fixed_content = fix_zero_carbon_manual(fixed_content)
        
        # Write the fixed content
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(fixed_content)
        
        print(f"  Fixed: {len(fixed_content):,} characters, {len(fixed_content.splitlines())} lines")
        print(f"  Saved to: {output_file}")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Error processing {input_file.name}: {e}")
        return False

def backup_original_file(file_path: Path):
    """
    Create a backup of the original file.
    
    Args:
        file_path: Path to the file to backup
    """
    backup_path = file_path.with_suffix(file_path.suffix + '.backup')
    try:
        import shutil
        shutil.copy2(file_path, backup_path)
        print(f"  Backup created: {backup_path}")
        return True
    except Exception as e:
        print(f"  ❌ Failed to create backup: {e}")
        return False

def main():
    """Main function to fix all processed text files."""
    print("🔧 FIXING PROCESSED TEXT FILES")
    print("=" * 60)
    
    # Path to processed books directory
    input_dir = Path("../Process-Books/data/processed")
    
    if not input_dir.exists():
        print(f"❌ Processed books directory not found: {input_dir}")
        return
    
    processed_count = 0
    total_count = 0
    
    # Process each document directory
    for doc_dir in input_dir.iterdir():
        if not doc_dir.is_dir():
            continue
        
        print(f"\n📖 Processing: {doc_dir.name}")
        
        # Find the processed text file
        text_file = doc_dir / f"{doc_dir.name}_RAG_READY.txt"
        if not text_file.exists():
            print(f"  ❌ No processed text file found")
            continue
        
        total_count += 1
        
        # Determine document type for special handling
        doc_type = None
        if "wound" in doc_dir.name.lower() or "closure" in doc_dir.name.lower():
            doc_type = "wound_closure"
        elif "bee" in doc_dir.name.lower() or "honey" in doc_dir.name.lower():
            doc_type = "beekeeping"
        elif "carbon" in doc_dir.name.lower() or "zero" in doc_dir.name.lower():
            doc_type = "zero_carbon"
        
        # Create backup
        backup_original_file(text_file)
        
        # Process the file
        if process_text_file(text_file, text_file, doc_type):
            processed_count += 1
    
    print(f"\n" + "=" * 60)
    print("📋 PROCESSING COMPLETE")
    print("=" * 60)
    print(f"Total files found: {total_count}")
    print(f"Successfully processed: {processed_count}")
    print(f"Failed: {total_count - processed_count}")
    
    if processed_count > 0:
        print(f"\n✅ Processed text files have been fixed!")
        print(f"   - Added proper paragraph breaks")
        print(f"   - Restored chapter/section structure")
        print(f"   - Improved sentence formatting")
        print(f"   - Original files backed up with .backup extension")
        print(f"\n🔄 Next steps:")
        print(f"   1. Rebuild the RAG index with the fixed content")
        print(f"   2. Test retrieval quality")
        print(f"   3. Verify that chunks preserve semantic meaning")

if __name__ == "__main__":
    main()

