#!/usr/bin/env python3
"""
Setup script untuk Python Machine Learning Examples Repository.
Mengatur environment dan dependencies yang diperlukan.
"""

import os
import sys
import subprocess

def run_command(command):
    """Run shell command dan tampilkan output."""
    print(f"Running: {command}")
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    
    if result.returncode == 0:
        print("✅ Success!")
        if result.stdout:
            print(result.stdout)
    else:
        print("❌ Error!")
        print(result.stderr)
        return False
    return True

def check_python_version():
    """Check Python version compatibility."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8+ diperlukan!")
        print(f"Current version: {version.major}.{version.minor}.{version.micro}")
        return False
    
    print(f"✅ Python version OK: {version.major}.{version.minor}.{version.micro}")
    return True

def create_directory_structure():
    """Buat struktur direktori yang diperlukan."""
    directories = [
        'classification/results',
        'regression/results', 
        'clustering/results',
        'dimensionality_reduction/results',
        'anomaly_detection/results',
        'utils',
        'notebooks',
        'docs'
    ]
    
    print("Creating directory structure...")
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"  📁 {directory}")
    
    print("✅ Directory structure created!")

def install_dependencies():
    """Install dependencies dari requirements.txt."""
    print("Installing dependencies...")
    
    # Check if requirements.txt exists
    if not os.path.exists('requirements.txt'):
        print("❌ requirements.txt not found!")
        return False
    
    # Install requirements
    if not run_command(f"{sys.executable} -m pip install -r requirements.txt"):
        print("❌ Failed to install dependencies!")
        return False
    
    print("✅ Dependencies installed successfully!")
    return True

def create_init_files():
    """Buat __init__.py files untuk Python packages."""
    packages = ['utils', 'classification', 'regression', 'clustering', 
               'dimensionality_reduction', 'anomaly_detection']
    
    print("Creating __init__.py files...")
    for package in packages:
        init_file = os.path.join(package, '__init__.py')
        if not os.path.exists(init_file):
            with open(init_file, 'w') as f:
                f.write(f'"""{package.replace("_", " ").title()} module."""\n')
            print(f"  📄 {init_file}")
    
    print("✅ Package files created!")

def create_config_file():
    """Buat config file untuk settings."""
    config_content = """# Configuration file untuk ML Examples
# Modify sesuai kebutuhan

# Plotting settings
FIGURE_SIZE = (8, 6)
DPI = 300
SAVE_PLOTS = True
PLOT_STYLE = 'default'

# Model settings
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# Output settings
RESULTS_DIR = 'results'
SAVE_MODELS = False
VERBOSE = True
"""
    
    with open('config.py', 'w') as f:
        f.write(config_content)
    
    print("✅ Config file created: config.py")

def verify_installation():
    """Verify bahwa semua dependencies terinstall dengan benar."""
    print("Verifying installation...")
    
    required_packages = [
        'sklearn',
        'pandas', 
        'numpy',
        'matplotlib',
        'seaborn'
    ]
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"  ✅ {package}")
        except ImportError:
            print(f"  ❌ {package} - Not installed!")
            return False
    
    print("✅ All packages verified!")
    return True

def main():
    """Main setup function."""
    print("🚀 Setting up Python Machine Learning Examples Repository...")
    print("=" * 60)
    
    # Step 1: Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Step 2: Create directory structure
    create_directory_structure()
    
    # Step 3: Install dependencies
    if not install_dependencies():
        sys.exit(1)
    
    # Step 4: Create package files
    create_init_files()
    
    # Step 5: Create config file
    create_config_file()
    
    # Step 6: Verify installation
    if not verify_installation():
        print("❌ Installation verification failed!")
        sys.exit(1)
    
    # Success message
    print("=" * 60)
    print("🎉 Setup completed successfully!")
    print()
    print("Next steps:")
    print("1. Run any example: python classification/wine_classification.py")
    print("2. Check notebooks/ folder for Jupyter tutorials")
    print("3. Read docs/ for detailed explanations")
    print()
    print("Happy learning! 📚🤖")

if __name__ == "__main__":
    main()