#!/usr/bin/env python3
"""
Import Checker for Crypto Trading Signal System
Run this script to verify all dependencies are installed correctly.
"""
import importlib
import sys
import platform
from typing import Dict, List, Tuple

# Colors for terminal output
GREEN = '\033[92m'
RED = '\033[91m'
YELLOW = '\033[93m'
BLUE = '\033[94m'
RESET = '\033[0m'

def print_colored(text: str, color: str):
    """Print colored text if terminal supports it"""
    if sys.platform == 'win32':
        print(text)  # Windows doesn't support ANSI colors well
    else:
        print(f"{color}{text}{RESET}")

class ImportChecker:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.warnings = 0
        
    def check_import(self, module_name: str, package_name: str = None) -> bool:
        """Try to import a module and report status"""
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, '__version__', 'unknown')
            print_colored(f"  ✅ {module_name:<20} {version:>10}", GREEN)
            self.passed += 1
            return True
        except ImportError as e:
            pkg = package_name or module_name
            print_colored(f"  ❌ {module_name:<20} not found - pip install {pkg}", RED)
            self.failed += 1
            return False
        except Exception as e:
            print_colored(f"  ⚠️ {module_name:<20} warning: {str(e)[:50]}", YELLOW)
            self.warnings += 1
            return False
    
    def check_file(self, filename: str) -> bool:
        """Check if a local file exists"""
        import os
        if os.path.exists(filename):
            print_colored(f"  ✅ {filename:<20}", GREEN)
            self.passed += 1
            return True
        else:
            print_colored(f"  ❌ {filename:<20} not found", RED)
            self.failed += 1
            return False
    
    def run_checks(self):
        """Run all import checks"""
        print("=" * 60)
        print_colored("🔍 IMPORT CHECKER - Crypto Trading Signal System", BLUE)
        print(f"Python: {sys.version.split()[0]} on {platform.system()}")
        print("=" * 60)
        
        # ===== CRITICAL DEPENDENCIES =====
        print_colored("\n📦 CRITICAL DEPENDENCIES:", BLUE)
        self.check_import('numpy', 'numpy')
        self.check_import('pandas', 'pandas')
        self.check_import('ccxt', 'ccxt')
        
        # ===== TECHNICAL ANALYSIS =====
        print_colored("\n📊 TECHNICAL ANALYSIS:", BLUE)
        self.check_import('ta', 'ta')  # technical analysis library
        self.check_import('scipy', 'scipy')
        self.check_import('statsmodels', 'statsmodels')
        
        # ===== ML & STATISTICS =====
        print_colored("\n🤖 MACHINE LEARNING (Optional):", BLUE)
        self.check_import('sklearn', 'scikit-learn')
        self.check_import('joblib', 'joblib')
        
        # ===== LOCAL MODULES =====
        print_colored("\n📁 LOCAL MODULES:", BLUE)
        local_modules = [
            'config',
            'logger',
            'directory_manager',
            'signal_model',
            'data_fetcher',
            'market_regime',
            'technical_pipeline',
            'mtf_pipeline',
            'smart_money_pipeline',
            'light_confirm_pipeline',
            'risk_pipeline',
            'timing_pipeline',
            'final_scoring_pipeline',
            'signal_validator',
            'performance_tracker'
        ]
        
        for module in local_modules:
            self.check_file(f"{module}.py")
        
        # ===== SUMMARY =====
        print("\n" + "=" * 60)
        print_colored("📊 SUMMARY:", BLUE)
        print(f"  ✅ Passed:    {self.passed}")
        print_colored(f"  ❌ Failed:    {self.failed}", RED if self.failed > 0 else GREEN)
        print_colored(f"  ⚠️ Warnings:  {self.warnings}", YELLOW if self.warnings > 0 else GREEN)
        
        if self.failed == 0:
            print_colored("\n✅ ALL CHECKS PASSED! You're ready to run the system.", GREEN)
            print("\nRun: python main.py")
        else:
            print_colored("\n❌ Some checks failed. Install missing dependencies:", RED)
            print("  pip install -r requirements_ml.txt")
        
        print("=" * 60)
        
        return self.failed == 0

def main():
    checker = ImportChecker()
    success = checker.run_checks()
    sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()