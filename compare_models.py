#!/usr/bin/env python3
"""
Compare baseline and KG-enhanced SOAP note generation
"""
import sys
import os
sys.path.append('src')

import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer
from knowledge_graph.kg_integration import (
    MedicalEntityExtractor, UMLSKnowledgeGraph, KnowledgeGraphProcessor
)

def load_baseline_model():
    """Load the trained baseline model"""
    # Try better_baseline first (1000 samples, 3 epochs)
    try:
        model = T5ForConditionalGeneration.from_pretrained("results/better_baseline")
        tokenizer = T5Tokenizer.from_pretrained("results/better_baseline")
        print("✅ Loaded BETTER trained baseline model (1000 samples, 3 epochs)")
        return model, tokenizer
    except:
        pass
    
    # Try simple_baseline (100 samples, 1 epoch)
    try:
        model = T5ForConditionalGeneration.from_pretrained("results/simple_baseline")
        tokenizer = T5Tokenizer.from_pretrained("results/simple_baseline")
        print("✅ Loaded simple baseline model (100 samples, 1 epoch)")
        return model, tokenizer
    except:
        print("⚠️ No trained model found, using base T5")
        model = T5ForConditionalGeneration.from_pretrained("t5-base")
        tokenizer = T5Tokenizer.from_pretrained("t5-base")
        return model, tokenizer

def generate_baseline_soap(model, tokenizer, dialogue):
    """Generate SOAP note with baseline model"""
    model.to('cpu')  # Ensure CPU for compatibility
    
    input_text = f"Generate SOAP note: {dialogue}"
    inputs = tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=256,
            num_beams=3,
            early_stopping=True,
            do_sample=False,
            temperature=0.7
        )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated_text

def generate_kg_enhanced_soap(model, tokenizer, dialogue, kg_processor):
    """Generate SOAP note with KG enhancement (simulated)"""
    model.to('cpu')
    
    # Extract medical entities
    entities = kg_processor.entity_extractor.extract_entities(dialogue)
    
    # Get related concepts
    related_concepts = []
    for entity in entities:
        concepts = kg_processor.knowledge_graph.find_related_concepts(entity['text'])
        related_concepts.extend(concepts)
    
    # Create enhanced prompt with medical knowledge
    kg_context = ""
    if related_concepts:
        concept_names = [concept[1] for concept in related_concepts[:5]]  # Top 5 concepts
        kg_context = f" Medical context: {', '.join(concept_names)}."
    
    input_text = f"Generate SOAP note:{kg_context} {dialogue}"
    inputs = tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=256,
            num_beams=3,
            early_stopping=True,
            do_sample=False,
            temperature=0.7
        )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated_text, entities, related_concepts

def compare_soap_generation():
    """Compare baseline vs KG-enhanced SOAP generation"""
    
    print("🏥 SOAP Note Generation Comparison")
    print("=" * 60)
    
    # Load models
    print("📦 Loading models...")
    baseline_model, tokenizer = load_baseline_model()
    
    # Initialize KG components
    print("🕸️ Initializing knowledge graph...")
    kg_processor = KnowledgeGraphProcessor()
    
    # Test dialogues
    test_dialogues = [
        {
            "dialogue": "Doctor: What brings you in today? Patient: I've been having chest pain for the past 2 hours. It's a sharp pain that gets worse when I breathe. Doctor: Any shortness of breath? Patient: Yes, and I feel dizzy. Doctor: Let me check your vitals.",
            "description": "Chest Pain Case"
        },
        {
            "dialogue": "Doctor: How are you feeling? Patient: I have a terrible headache and fever since yesterday. Doctor: What's your temperature? Patient: It was 101.5°F this morning. Doctor: Any nausea or vomiting? Patient: Yes, I threw up twice.",
            "description": "Fever and Headache Case"
        },
        {
            "dialogue": "Doctor: What's the problem today? Patient: My blood sugar has been really high lately, around 300. Doctor: Are you taking your medication? Patient: I ran out last week and haven't refilled it. Doctor: Any increased thirst or urination? Patient: Yes, both.",
            "description": "Diabetes Management Case"
        }
    ]
    
    for i, test_case in enumerate(test_dialogues, 1):
        dialogue = test_case["dialogue"]
        description = test_case["description"]
        
        print(f"\n🔍 Test Case {i}: {description}")
        print("-" * 50)
        print(f"Dialogue: {dialogue[:100]}...")
        
        # Generate with baseline model
        print("\n🤖 Baseline Model Output:")
        try:
            baseline_output = generate_baseline_soap(baseline_model, tokenizer, dialogue)
            print(f"Generated: {baseline_output}")
        except Exception as e:
            print(f"Error: {e}")
            baseline_output = "Error generating baseline output"
        
        # Generate with KG enhancement
        print("\n🧠 KG-Enhanced Model Output:")
        try:
            kg_output, entities, concepts = generate_kg_enhanced_soap(
                baseline_model, tokenizer, dialogue, kg_processor
            )
            print(f"Extracted Entities: {[e['text'] for e in entities]}")
            print(f"Related Concepts: {[c[1] for c in concepts[:3]]}")
            print(f"Generated: {kg_output}")
        except Exception as e:
            print(f"Error: {e}")
            kg_output = "Error generating KG-enhanced output"
        
        # Simple comparison
        print("\n📊 Comparison:")
        print(f"Baseline length: {len(baseline_output.split())} words")
        print(f"KG-enhanced length: {len(kg_output.split())} words")
        
        # Check for medical terms
        medical_terms = ['pain', 'fever', 'blood', 'pressure', 'diabetes', 'medication', 'symptoms']
        baseline_medical = sum(1 for term in medical_terms if term.lower() in baseline_output.lower())
        kg_medical = sum(1 for term in medical_terms if term.lower() in kg_output.lower())
        
        print(f"Medical terms - Baseline: {baseline_medical}, KG-enhanced: {kg_medical}")
        
        print("\n" + "="*60)
    
    # Summary
    print("\n📋 Summary:")
    print("✅ Baseline Model: Fast, general text generation")
    print("✅ KG-Enhanced Model: Incorporates medical knowledge and entity relationships")
    print("🎯 KG enhancement should provide:")
    print("   - More accurate medical terminology")
    print("   - Better clinical reasoning in Assessment/Plan")
    print("   - Reduced hallucinations")
    print("   - Contextually relevant medical concepts")

def analyze_medical_knowledge():
    """Analyze the medical knowledge graph"""
    print("\n🕸️ Medical Knowledge Graph Analysis")
    print("=" * 50)
    
    kg_processor = KnowledgeGraphProcessor()
    
    # Test entity extraction
    test_symptoms = [
        "chest pain", "fever", "headache", "diabetes", "hypertension", 
        "shortness of breath", "nausea", "vomiting"
    ]
    
    print("🔍 Entity Recognition & Knowledge Retrieval:")
    for symptom in test_symptoms:
        entities = kg_processor.entity_extractor.extract_entities(symptom)
        concepts = kg_processor.knowledge_graph.find_related_concepts(symptom)
        
        print(f"\n'{symptom}':")
        print(f"  Entities found: {len(entities)}")
        print(f"  Related concepts: {[c[1] for c in concepts[:3]]}")

if __name__ == "__main__":
    compare_soap_generation()
    analyze_medical_knowledge()