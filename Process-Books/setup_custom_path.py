#!/usr/bin/env python3
"""
Helper script to set up custom document paths for Prepper-AI-Model.
"""

import json
import os
from pathlib import Path
import sys

def setup_custom_path():
    """Interactive setup for custom document path."""
    
    print("Prepper-AI-Model Custom Path Setup")
    print("=" * 50)
    print()
    
    # Show current configuration
    config_file = Path("config/default_config.json")
    if config_file.exists():
        with open(config_file, 'r') as f:
            config = json.load(f)
        current_path = config.get('input_dir', 'Not set')
        print(f"Current input directory: {current_path}")
    else:
        print("No configuration file found.")
        return
    
    print("\nPath Examples:")
    print("1. Network Share (Windows): \\\\SERVER\\Share\\Documents\\Books")
    print("2. Network Share (UNC): //SERVER/Share/Documents/Books")
    print("3. Mapped Drive: Z:\\Documents\\Books")
    print("4. Local Path: C:\\Users\\YourName\\Documents\\Books")
    print("5. Relative Path: ../Documents/Books")
    print("6. Keep current: (press Enter)")
    print()
    
    # Get user input
    new_path = input("Enter your document path (or press Enter to keep current): ").strip()
    
    if not new_path:
        print("Keeping current path.")
        return
    
    # Validate path
    path_obj = Path(new_path)
    if not path_obj.exists():
        print(f"⚠️  Warning: Path '{new_path}' does not exist.")
        continue_setup = input("Continue anyway? (y/N): ").strip().lower()
        if continue_setup != 'y':
            print("Setup cancelled.")
            return
    else:
        print(f"✓ Path '{new_path}' exists.")
    
    # Update configuration
    config['input_dir'] = new_path
    
    # Backup current config
    backup_file = Path("config/default_config.json.backup")
    if config_file.exists():
        with open(config_file, 'r') as f:
            with open(backup_file, 'w') as bf:
                bf.write(f.read())
        print(f"✓ Backup created: {backup_file}")
    
    # Write new config
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"✓ Configuration updated with new path: {new_path}")
    print()
    print("Next steps:")
    print("1. Test the path: python test_setup.py")
    print("2. Run processing: python src/main.py")
    print("3. Check output in: data/processed/")

def test_path_access():
    """Test if the configured path is accessible."""
    
    config_file = Path("config/default_config.json")
    if not config_file.exists():
        print("Configuration file not found.")
        return
    
    with open(config_file, 'r') as f:
        config = json.load(f)
    
    input_path = config.get('input_dir', '')
    if not input_path:
        print("No input directory configured.")
        return
    
    print(f"Testing access to: {input_path}")
    
    path_obj = Path(input_path)
    
    if not path_obj.exists():
        print("✗ Path does not exist.")
        return
    
    if not path_obj.is_dir():
        print("✗ Path is not a directory.")
        return
    
    print("✓ Path exists and is accessible.")
    
    # Count supported files
    supported_extensions = {'.pdf', '.epub', '.mobi', '.docx', '.html', '.htm', '.txt'}
    file_count = 0
    
    for ext in supported_extensions:
        files = list(path_obj.rglob(f"*{ext}"))
        file_count += len(files)
        if files:
            print(f"  Found {len(files)} {ext} files")
    
    if file_count == 0:
        print("⚠️  No supported document files found.")
        print("Supported formats: PDF, EPUB, MOBI, DOCX, HTML, TXT")
    else:
        print(f"✓ Total supported files: {file_count}")

def main():
    """Main function."""
    if len(sys.argv) > 1:
        command = sys.argv[1].lower()
        if command == "test":
            test_path_access()
        elif command == "setup":
            setup_custom_path()
        else:
            print("Usage: python setup_custom_path.py [setup|test]")
    else:
        print("Prepper-AI-Model Custom Path Setup")
        print("=" * 50)
        print()
        print("Commands:")
        print("  setup  - Configure custom document path")
        print("  test   - Test current path access")
        print()
        print("Examples:")
        print("  python setup_custom_path.py setup")
        print("  python setup_custom_path.py test")

if __name__ == "__main__":
    main()

