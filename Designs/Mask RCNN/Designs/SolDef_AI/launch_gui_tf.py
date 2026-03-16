"""
PCB Defect Detector - GUI Launcher
Choose between Tkinter (Desktop) and Streamlit (Web) interfaces
"""

import subprocess
import sys
import os

def main():
    """Interactive launcher menu"""
    print("\n" + "="*60)
    print("🔍 PCB DEFECT DETECTOR - GUI LAUNCHER")
    print("="*60)
    print("\nChoose your interface:\n")
    print("1. 🌐 Streamlit Web App (TensorFlow) - RECOMMENDED")
    print("   └─ Modern web interface, best for visualizations")
    print("\n2. 🪟 Tkinter Desktop App (TensorFlow)")
    print("   └─ Traditional desktop, no browser needed")
    print("\n3. 🌐 Streamlit (PyTorch/Detectron2)")
    print("   └─ Original PyTorch version")
    print("\n4. 🪟 Tkinter (PyTorch/Detectron2)")
    print("   └─ Desktop version with PyTorch")
    print("\n0. ❌ Exit")
    print("\n" + "="*60)
    
    while True:
        choice = input("\nEnter your choice (0-4): ").strip()
        
        if choice == "0":
            print("\nGoodbye! 👋")
            sys.exit(0)
        
        elif choice == "1":
            print("\n🌐 Starting Streamlit Web App (TensorFlow)...")
            print("Opening http://localhost:8501 in your browser...\n")
            try:
                subprocess.run(
                    [sys.executable, "-m", "streamlit", "run", "app_streamlit_tf.py"],
                    cwd=os.path.dirname(os.path.abspath(__file__))
                )
            except Exception as e:
                print(f"Error starting Streamlit: {e}")
                print("\nTry running manually:")
                print("python -m streamlit run app_streamlit_tf.py")
            break
        
        elif choice == "2":
            print("\n🪟 Starting Tkinter App (TensorFlow)...\n")
            try:
                subprocess.run(
                    [sys.executable, "app_tkinter_tf.py"],
                    cwd=os.path.dirname(os.path.abspath(__file__))
                )
            except Exception as e:
                print(f"Error starting Tkinter: {e}")
                print("\nTry running manually:")
                print("python app_tkinter_tf.py")
            break
        
        elif choice == "3":
            print("\n🌐 Starting Streamlit Web App (PyTorch)...")
            print("Opening http://localhost:8501 in your browser...\n")
            try:
                subprocess.run(
                    [sys.executable, "-m", "streamlit", "run", "app_streamlit.py"],
                    cwd=os.path.dirname(os.path.abspath(__file__))
                )
            except Exception as e:
                print(f"Error starting Streamlit: {e}")
                print("\nTry running manually:")
                print("python -m streamlit run app_streamlit.py")
            break
        
        elif choice == "4":
            print("\n🪟 Starting Tkinter App (PyTorch)...\n")
            try:
                subprocess.run(
                    [sys.executable, "app_tkinter.py"],
                    cwd=os.path.dirname(os.path.abspath(__file__))
                )
            except Exception as e:
                print(f"Error starting Tkinter: {e}")
                print("\nTry running manually:")
                print("python app_tkinter.py")
            break
        
        else:
            print("\n❌ Invalid choice. Please enter 0-4.")


if __name__ == "__main__":
    main()
