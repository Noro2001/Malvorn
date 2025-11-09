#!/usr/bin/env python3
"""
Installation verification script for Malvorn.

Run this after installation to verify everything is set up correctly.
"""

import sys
from pathlib import Path


def print_header(text: str) -> None:
    """Print a formatted header."""
    print(f"\n{'='*60}")
    print(f" {text}")
    print(f"{'='*60}\n")


def check_python_version() -> bool:
    """Check if Python version is 3.11+."""
    print("Checking Python version...")
    version = sys.version_info
    if version.major >= 3 and version.minor >= 11:
        print(f"[OK] Python {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        print(f"[FAIL] Python {version.major}.{version.minor}.{version.micro} (3.11+ required)")
        return False


def check_imports() -> tuple[int, int]:
    """Check if critical modules can be imported."""
    print("\nChecking module imports...")
    
    modules = [
        ("pandas", "pandas"),
        ("numpy", "numpy"),
        ("yaml", "PyYAML"),
        ("pydantic", "pydantic"),
        ("MetaTrader5", "MetaTrader5"),
        ("feedparser", "feedparser"),
        ("requests", "requests"),
        ("optuna", "optuna"),
        ("sklearn", "scikit-learn"),
    ]
    
    optional_modules = [
        ("telegram", "python-telegram-bot"),
        ("arch", "arch"),
    ]
    
    success = 0
    failed = 0
    
    # Check required modules
    for module_name, package_name in modules:
        try:
            __import__(module_name)
            print(f"  [OK] {package_name}")
            success += 1
        except ImportError:
            print(f"  [FAIL] {package_name} (REQUIRED)")
            failed += 1
    
    # Check optional modules
    for module_name, package_name in optional_modules:
        try:
            __import__(module_name)
            print(f"  [OK] {package_name} (optional)")
        except ImportError:
            print(f"  [WARN] {package_name} (optional, not installed)")
    
    return success, failed


def check_project_structure() -> bool:
    """Check if project structure is correct."""
    print("\nChecking project structure...")
    
    required_dirs = [
        "src/utils",
        "src/io",
        "src/broker",
        "src/datafeed",
        "src/indicators",
        "src/strategy",
        "src/training",
        "src/ml",
        "src/backtest",
        "tests",
    ]
    
    required_files = [
        "README.md",
        "requirements.txt",
        "config.yaml",
        ".env.example",
        "Makefile",
        "Dockerfile",
        "docker-compose.yml",
        "src/main.py",
        "src/runner.py",
    ]
    
    all_good = True
    
    for directory in required_dirs:
        if Path(directory).is_dir():
            print(f"  [OK] {directory}/")
        else:
            print(f"  [FAIL] {directory}/ (missing)")
            all_good = False
    
    for file in required_files:
        if Path(file).is_file():
            print(f"  [OK] {file}")
        else:
            print(f"  [FAIL] {file} (missing)")
            all_good = False
    
    return all_good


def check_syntax() -> bool:
    """Check Python syntax of all source files."""
    print("\nChecking Python syntax...")
    
    import ast
    
    src_files = list(Path("src").rglob("*.py"))
    test_files = list(Path("tests").rglob("*.py"))
    all_files = src_files + test_files
    
    errors = []
    
    for file_path in all_files:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                source = f.read()
            ast.parse(source, filename=str(file_path))
        except SyntaxError as e:
            errors.append((file_path, str(e)))
        except Exception as e:
            errors.append((file_path, f"Error reading file: {e}"))
    
    if not errors:
        print(f"  [OK] All {len(all_files)} Python files have valid syntax")
        return True
    else:
        print(f"  [FAIL] {len(errors)} file(s) have syntax errors:")
        for file_path, error in errors:
            print(f"    - {file_path}: {error}")
        return False


def check_config() -> bool:
    """Check if config.yaml is valid."""
    print("\nChecking configuration...")
    
    try:
        import yaml
        with open("config.yaml") as f:
            config = yaml.safe_load(f)
        
        # Check required sections
        required_sections = ["app", "symbols", "timeframes", "risk", "news", "indicators"]
        missing = [s for s in required_sections if s not in config]
        
        if missing:
            print(f"  [FAIL] config.yaml missing sections: {', '.join(missing)}")
            return False
        
        print("  [OK] config.yaml is valid")
        return True
        
    except Exception as e:
        print(f"  [FAIL] config.yaml error: {e}")
        return False


def check_env() -> bool:
    """Check if .env file exists."""
    print("\nChecking environment file...")
    
    if Path(".env").exists():
        print("  [OK] .env file exists")
        return True
    else:
        print("  [WARN] .env file not found (copy from .env.example and configure)")
        return False


def main():
    """Run all verification checks."""
    print_header("Malvorn - Installation Verification")
    
    print("This script will verify your installation is set up correctly.\n")
    
    results = []
    
    # Check Python version
    results.append(("Python Version", check_python_version()))
    
    # Check imports
    success, failed = check_imports()
    results.append(("Module Imports", failed == 0))
    
    # Check project structure
    results.append(("Project Structure", check_project_structure()))
    
    # Check syntax
    results.append(("Python Syntax", check_syntax()))
    
    # Check config
    results.append(("Configuration", check_config()))
    
    # Check env
    env_exists = check_env()
    results.append(("Environment File", env_exists))
    
    # Summary
    print_header("Verification Summary")
    
    all_passed = all(result for _, result in results)
    
    for check_name, passed in results:
        status = "[PASS]" if passed else "[FAIL]"
        print(f"  {status:8} {check_name}")
    
    print()
    
    if all_passed:
        print("SUCCESS: All checks passed! Your installation is ready.")
        print("\nNext steps:")
        print("  1. Edit .env with your MT5 credentials")
        print("  2. Review config.yaml settings")
        print("  3. Run: python -m src.runner --mode paper --symbol XAUUSD")
        return 0
    else:
        print("WARNING: Some checks failed. Please fix the issues above.")
        print("\nCommon fixes:")
        print("  - Install dependencies: pip install -r requirements.txt")
        print("  - Create .env file: cp .env.example .env")
        print("  - Check project structure is complete")
        return 1


if __name__ == "__main__":
    sys.exit(main())

