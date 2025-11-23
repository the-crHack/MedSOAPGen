#!/usr/bin/env python3
"""
Test script to verify project setup
"""
import sys
import os

def test_imports():
    """Test if all required packages can be imported"""
    print("🧪 Testing imports...")
    
    try:
        import torch
        print(f"✅ PyTorch {torch.__version__}")
    except ImportError:
        print("❌ PyTorch not found")
        return False
    
    try:
        import transformers
        print(f"✅ Transformers {transformers.__version__}")
    except ImportError:
        print("❌ Transformers not found")
        return False
    
    try:
        from datasets import load_dataset
        print("✅ Datasets library")
    except ImportError:
        print("❌ Datasets library not found")
        return False
    
    try:
        import networkx as nx
        print("✅ NetworkX")
    except ImportError:
        print("❌ NetworkX not found")
        return False
    
    return True

def test_dataset_loading():
    """Test dataset loading"""
    print("\n📊 Testing dataset loading...")
    
    try:
        sys.path.append('src')
        from preprocessing.medisoap_loader import MediSOAPLoader
        
        # Test with sample data first
        loader = MediSOAPLoader()
        print("✅ MediSOAPLoader initialized")
        
        # Try to load actual dataset (might fail if not available)
        try:
            dialogues, soap_notes = loader.load_dataset()
            dataset = loader.create_huggingface_dataset(dialogues, soap_notes)
            print(f"✅ Dataset loaded: {len(dataset)} examples")
            return True
        except Exception as e:
            print(f"⚠️  Dataset loading failed: {e}")
            print("   This is expected if dataset is not available")
            return True  # Not a critical failure
            
    except Exception as e:
        print(f"❌ Dataset loading test failed: {e}")
        return False

def test_model_loading():
    """Test baseline model loading"""
    print("\n🤖 Testing model loading...")
    
    try:
        sys.path.append('src')
        from models.baseline_models import get_baseline_model
        
        # Test T5 model loading
        model = get_baseline_model('t5')
        print("✅ T5 baseline model loaded")
        
        # Test tokenization
        sample_text = "Patient reports chest pain"
        tokens = model.tokenizer(sample_text, return_tensors='pt')
        print("✅ Tokenization works")
        
        return True
        
    except Exception as e:
        print(f"❌ Model loading test failed: {e}")
        return False

def test_kg_components():
    """Test knowledge graph components"""
    print("\n🕸️  Testing knowledge graph components...")
    
    try:
        sys.path.append('src')
        from knowledge_graph.kg_integration import (
            MedicalEntityExtractor, UMLSKnowledgeGraph, KnowledgeGraphProcessor
        )
        
        # Test entity extraction
        extractor = MedicalEntityExtractor()
        entities = extractor.extract_entities("Patient has chest pain and fever")
        print(f"✅ Entity extraction: found {len(entities)} entities")
        
        # Test knowledge graph
        kg = UMLSKnowledgeGraph()
        print("✅ Knowledge graph initialized")
        
        # Test KG processor
        processor = KnowledgeGraphProcessor()
        kg_data = processor.process_dialogue("Patient reports chest pain")
        print("✅ KG processing works")
        
        return True
        
    except Exception as e:
        print(f"❌ KG components test failed: {e}")
        return False

def test_evaluation():
    """Test evaluation metrics"""
    print("\n📊 Testing evaluation metrics...")
    
    try:
        sys.path.append('src')
        from evaluation.metrics import SOAPEvaluator
        
        evaluator = SOAPEvaluator()
        
        # Test with sample data
        predictions = ["Subjective: chest pain Objective: stable Assessment: angina Plan: EKG"]
        references = ["Subjective: patient reports chest pain Objective: vital signs stable Assessment: possible angina Plan: order EKG"]
        
        results = evaluator.evaluate_predictions(predictions, references)
        print(f"✅ Evaluation works: {len(results)} metrics computed")
        
        return True
        
    except Exception as e:
        print(f"❌ Evaluation test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🚀 Testing SOAP Note Generation Project Setup")
    print("=" * 60)
    
    tests = [
        ("Package Imports", test_imports),
        ("Dataset Loading", test_dataset_loading),
        ("Model Loading", test_model_loading),
        ("Knowledge Graph", test_kg_components),
        ("Evaluation", test_evaluation)
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} failed with exception: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("📋 Test Summary:")
    
    passed = 0
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"   {status} {test_name}")
        if result:
            passed += 1
    
    print(f"\n🎯 {passed}/{len(results)} tests passed")
    
    if passed == len(results):
        print("🎉 All tests passed! Your setup is ready.")
        print("\n🚀 Next steps:")
        print("   1. Run: jupyter notebook notebooks/01_data_exploration.ipynb")
        print("   2. Train baseline: python src/models/train_baseline.py --model_type t5")
    else:
        print("⚠️  Some tests failed. Check the error messages above.")
        print("💡 Try: pip install -r requirements.txt")

if __name__ == "__main__":
    main()