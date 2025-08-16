#!/usr/bin/env python3
"""
Marker PDF Extractor Installation Script
Helps users install and configure Marker for the Prepper-AI-Model project.
"""

import subprocess
import sys
import os
from pathlib import Path
import platform


def run_command(command, description):
    """Run a command and handle errors."""
    print(f"🔧 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False


def check_python_version():
    """Check if Python version is compatible."""
    print("🐍 Checking Python version...")
    
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"❌ Python {version.major}.{version.minor} is not supported")
        print("💡 Please use Python 3.8 or higher")
        return False
    
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} is compatible")
    return True


def check_pip():
    """Check if pip is available."""
    print("📦 Checking pip availability...")
    
    try:
        result = subprocess.run([sys.executable, "-m", "pip", "--version"], 
                              capture_output=True, text=True, check=True)
        print(f"✅ pip is available: {result.stdout.strip()}")
        return True
    except subprocess.CalledProcessError:
        print("❌ pip is not available")
        return False


def install_marker_pypi():
    """Install Marker from PyPI."""
    print("\n📦 Installing Marker from PyPI...")
    
    command = f"{sys.executable} -m pip install marker-pdf"
    return run_command(command, "Installing Marker from PyPI")


def install_marker_source():
    """Install Marker from source."""
    print("\n📦 Installing Marker from source...")
    
    # Clone Marker repository
    clone_command = "git clone https://github.com/datalab-to/marker.git"
    if not run_command(clone_command, "Cloning Marker repository"):
        return False
    
    # Change to marker directory and install
    install_command = "cd marker && pip install -e ."
    return run_command(install_command, "Installing Marker from source")


def verify_marker_installation():
    """Verify that Marker is properly installed."""
    print("\n🔍 Verifying Marker installation...")
    
    try:
        result = subprocess.run(["marker", "--help"], 
                              capture_output=True, text=True, check=True)
        print("✅ Marker is properly installed and working")
        print(f"Marker help output:\n{result.stdout[:200]}...")
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("❌ Marker is not properly installed or not in PATH")
        return False


def install_dependencies():
    """Install project dependencies."""
    print("\n📦 Installing project dependencies...")
    
    requirements_file = Path("requirements.txt")
    if requirements_file.exists():
        command = f"{sys.executable} -m pip install -r requirements.txt"
        return run_command(command, "Installing project dependencies")
    else:
        print("⚠️ requirements.txt not found, skipping dependency installation")
        return True


def create_test_script():
    """Create a simple test script to verify Marker integration."""
    print("\n📝 Creating test script...")
    
    test_script = """#!/usr/bin/env python3
\"\"\"
Simple Marker test script
\"\"\"

import subprocess
import sys

def test_marker():
    try:
        result = subprocess.run(["marker", "--help"], 
                              capture_output=True, text=True, check=True)
        print("✅ Marker is working correctly!")
        print("You can now use Marker with the Prepper-AI-Model project.")
        return True
    except Exception as e:
        print(f"❌ Marker test failed: {e}")
        return False

if __name__ == "__main__":
    test_marker()
"""
    
    try:
        with open("test_marker_simple.py", "w") as f:
            f.write(test_script)
        print("✅ Test script created: test_marker_simple.py")
        return True
    except Exception as e:
        print(f"❌ Failed to create test script: {e}")
        return False


def get_installation_method():
    """Get user preference for installation method."""
    print("\n📋 Marker Installation Options:")
    print("1. Install from PyPI (recommended, faster)")
    print("2. Install from source (latest features)")
    print("3. Skip Marker installation")
    
    while True:
        choice = input("\nSelect installation method (1-3): ").strip()
        if choice in ["1", "2", "3"]:
            return choice
        print("Please enter 1, 2, or 3")


def main():
    """Main installation function."""
    print("🚀 Marker PDF Extractor Installation")
    print("=" * 50)
    
    # Check system requirements
    if not check_python_version():
        sys.exit(1)
    
    if not check_pip():
        print("❌ pip is required but not available")
        sys.exit(1)
    
    # Get installation method
    method = get_installation_method()
    
    if method == "3":
        print("⏭️ Skipping Marker installation")
        return
    
    # Install Marker
    success = False
    if method == "1":
        success = install_marker_pypi()
        if not success:
            print("⚠️ PyPI installation failed, trying source installation...")
            success = install_marker_source()
    elif method == "2":
        success = install_marker_source()
    
    if not success:
        print("❌ Marker installation failed")
        print("💡 Please try manual installation:")
        print("   pip install marker-pdf")
        print("   Or: git clone https://github.com/datalab-to/marker.git && cd marker && pip install -e .")
        sys.exit(1)
    
    # Verify installation
    if not verify_marker_installation():
        print("❌ Marker verification failed")
        print("💡 Please check your PATH and try again")
        sys.exit(1)
    
    # Install project dependencies
    install_dependencies()
    
    # Create test script
    create_test_script()
    
    print("\n🎉 Marker installation completed successfully!")
    print("\n📝 Next steps:")
    print("1. Run the test script: python test_marker_simple.py")
    print("2. Test the full integration: python test_marker_quorum_integration.py")
    print("3. Check the documentation: MARKER_INTEGRATION_GUIDE.md")
    print("4. Start processing your PDF documents!")
    
    print("\n💡 For more information, see:")
    print("   - MARKER_INTEGRATION_GUIDE.md")
    print("   - https://github.com/datalab-to/marker")


if __name__ == "__main__":
    main()
