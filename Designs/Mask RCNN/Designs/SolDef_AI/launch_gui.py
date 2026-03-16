#!/usr/bin/env python3
"""
GUI Launcher - Main entry point for PCB Defect Detector
Choose between Streamlit web app or Tkinter desktop app
"""

import sys
import subprocess
from pathlib import Path


def print_menu():
    """Print launch menu"""
    print("\n" + "="*60)
    print(" PCB DEFECT DETECTOR - GUI LAUNCHER ".center(60))
    print("="*60 + "\n")
    
    print("Choose your preferred interface:\n")
    print("1️⃣  Streamlit Web App (Recommended)")
    print("   • Modern web-based interface")
    print("   • Better visualizations")
    print("   • More features\n")
    
    print("2️⃣  Tkinter Desktop App")
    print("   • Traditional desktop interface")
    print("   • No web browser needed")
    print("   • Lightweight\n")
    
    print("Q️⃣  Quit\n")
    print("="*60)


def run_streamlit():
    """Run Streamlit app"""
    print("\n🚀 Starting Streamlit web app...")
    print("📱 Opening http://localhost:8501 in your browser\n")
    
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run",
            "app_streamlit.py"
        ])
    except Exception as e:
        print(f"❌ Error running Streamlit: {e}")
        print("\nTo install Streamlit, run:")
        print("  pip install streamlit")


def run_tkinter():
    """Run Tkinter app"""
    print("\n🚀 Starting Tkinter desktop app...\n")
    
    try:
        subprocess.run([sys.executable, "app_tkinter.py"])
    except Exception as e:
        print(f"❌ Error running Tkinter app: {e}")


def main():
    """Main launcher"""
    
    while True:
        print_menu()
        choice = input("Enter your choice (1/2/Q): ").strip().upper()
        
        if choice == "1":
            run_streamlit()
        elif choice == "2":
            run_tkinter()
        elif choice == "Q":
            print("\n👋 Goodbye!\n")
            sys.exit(0)
        else:
            print("\n❌ Invalid choice. Please try again.\n")


if __name__ == "__main__":
    main()
