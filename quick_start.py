#!/usr/bin/env python3
"""
Quick Start Script for SOAP Note Generation Project
"""
import os
import subprocess
import sys

def setup_environment():
    """Set up the project environment"""
    print("🚀 Setting up SOAP Note Generation Project...")
    
    # Create necessary directories
    os.makedirs("data", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    
    print("✅ Project structure created")

def install_dependencies():
    """Install required dependencies"""
    print("📦 Installing dependencies...")
    
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Dependencies installed successfully")
    except subprocess.CalledProcessError:
        print("❌ Failed to install dependencies. Please run: pip install -r requirements.txt")
        return False
    
    return True

def dataset_info():
    """Provide information about the dataset"""
    print("\n📊 Dataset Information:")
    print("=" * 50)
    print("✅ Using HuggingFace dataset: 'omi-health/medical-dialogue-to-soap-summary'")
    print("📦 Dataset will be automatically downloaded on first use")
    print("🔄 No manual download required!")
    print("\n📋 Dataset Features:")
    print("- Medical dialogues between doctors and patients")
    print("- Corresponding SOAP note summaries")
    print("- Pre-processed and ready for training")
    print("\n🎯 Perfect for:")
    print("- Baseline model training")
    print("- Knowledge graph enhancement")
    print("- Clinical NLP research")

def show_next_steps():
    """Show next steps for the user"""
    print("\n🎯 Next Steps:")
    print("=" * 50)
    print("1. Explore data: jupyter notebook notebooks/01_data_exploration.ipynb")
    print("2. Train baseline model:")
    print("   python src/models/train_baseline.py --model_type t5")
    print("3. Train KG-enhanced model:")
    print("   python src/models/train_kg_enhanced.py --base_model t5")
    print("4. Evaluate results:")
    print("   python src/evaluation/metrics.py")
    print("\n📋 Recommended Training Progression:")
    print("   1. T5-base baseline (fastest, good starting point)")
    print("   2. T5 + Knowledge Graph (enhanced accuracy)")
    print("   3. BioGPT baseline (domain-specific)")
    print("   4. BioGPT + Knowledge Graph (best performance)")
    print("\n📚 Knowledge Graph Integration:")
    print("   - Read: docs/knowledge_graph_integration.md")
    print("   - Two fusion methods: concatenate (simple) vs attention (advanced)")
    print("   - Uses UMLS medical ontology for entity linking")

def main():
    """Main setup function"""
    print("🏥 Medical SOAP Note Generation with Knowledge Graphs")
    print("=" * 60)
    
    # Setup environment
    setup_environment()
    
    # Install dependencies
    if not install_dependencies():
        return
    
    # Dataset info
    dataset_info()
    
    # Next steps
    show_next_steps()
    
    print("\n✨ Setup complete! Ready to start your SOAP note generation project.")

if __name__ == "__main__":
    main()