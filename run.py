#!/usr/bin/env python3
"""
Simple runner script for PDF Semantic Search
"""

import subprocess
import sys
import os

def main():
    print("🚀 Starting PDF Semantic Search...")
    
    # Check if virtual environment exists
    if not os.path.exists("venv"):
        print("📦 Creating virtual environment...")
        subprocess.run([sys.executable, "-m", "venv", "venv"], check=True)
    
    # Determine the correct Python executable
    if os.name == 'nt':  # Windows
        python_exe = "venv\\Scripts\\python.exe"
        pip_exe = "venv\\Scripts\\pip.exe"
    else:  # Unix/Linux/Mac
        python_exe = "venv/bin/python"
        pip_exe = "venv/bin/pip"
    
    # Install dependencies
    print("📚 Installing dependencies...")
    subprocess.run([pip_exe, "install", "-r", "requirements.txt"], check=True)
    
    # Create pdfs directory
    if not os.path.exists("pdfs"):
        print("📁 Creating pdfs directory...")
        os.makedirs("pdfs")
        print("📄 Please add your PDF files to the 'pdfs' directory")
    
    # Start Streamlit
    print("🌐 Starting Streamlit UI...")
    print("📍 Application will be available at: http://localhost:8501")
    print("🛑 Press Ctrl+C to stop the application")
    
    try:
        subprocess.run([python_exe, "-m", "streamlit", "run", "app.py", "--server.port=8501", "--server.address=localhost"], check=True)
    except KeyboardInterrupt:
        print("\n👋 Application stopped by user")
    except Exception as e:
        print(f"❌ Error starting application: {e}")

if __name__ == "__main__":
    main()
