#!/usr/bin/env python3
"""
Detailed comparison of SOAP note generation approaches
"""
import sys
import os
sys.path.append('src')

import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer
from knowledge_graph.kg_integration import (
    MedicalEntityExtractor, UMLSKnowledgeGraph, KnowledgeGraphProcessor
)

def load_models():
    """Load baseline model"""
    try:
        model = T5ForConditionalGeneration.from_pretrained("results/simple_baseline")
        tokenizer = T5Tokenizer.from_pretrained("results/simple_baseline")
        print("✅ Loaded trained baseline model")
    except:
        print("⚠️ Using base T5 model (not fine-tuned)")
        model = T5ForConditionalGeneration.from_pretrained("t5-base")
        tokenizer = T5Tokenizer.from_pretrained("t5-base")
    
    model.to('cpu')
    return model, tokenizer

def generate_detailed_soap(model, tokenizer, dialogue, use_kg=False, kg_processor=None):
    """Generate SOAP note with detailed parameters"""
    
    # Prepare input
    if use_kg and kg_processor:
        # Extract entities and get medical context
        entities = kg_processor.entity_extractor.extract_entities(dialogue)
        related_concepts = []
        for entity in entities:
            concepts = kg_processor.knowledge_graph.find_related_concepts(entity['text'])
            related_concepts.extend(concepts)
        
        # Add medical context to prompt
        if related_concepts:
            concept_names = [concept[1] for concept in related_concepts[:5]]
            medical_context = f" Consider medical conditions: {', '.join(concept_names)}."
            input_text = f"Generate detailed SOAP note:{medical_context} Dialogue: {dialogue}"
        else:
            input_text = f"Generate detailed SOAP note: Dialogue: {dialogue}"
        
        method = "KG-Enhanced"
    else:
        input_text = f"Generate detailed SOAP note: Dialogue: {dialogue}"
        method = "Baseline"
        entities = []
        related_concepts = []
    
    # Tokenize
    inputs = tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True)
    
    # Generate with better parameters
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=300,  # Longer output
            min_length=50,   # Minimum length
            num_beams=4,     # Better beam search
            early_stopping=True,
            do_sample=True,  # Enable sampling
            temperature=0.8, # Controlled randomness
            top_p=0.9,       # Nucleus sampling
            repetition_penalty=1.2,  # Reduce repetition
            length_penalty=1.0,
            no_repeat_ngram_size=3
        )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    return {
        'method': method,
        'generated_text': generated_text,
        'entities': entities,
        'related_concepts': related_concepts,
        'input_length': len(input_text.split()),
        'output_length': len(generated_text.split())
    }

def create_reference_soap_notes():
    """Create reference SOAP notes for comparison"""
    return {
        "chest_pain": {
            "dialogue": "Doctor: What brings you in today? Patient: I've been having chest pain for the past 2 hours. It's a sharp pain that gets worse when I breathe. Doctor: Any shortness of breath? Patient: Yes, and I feel dizzy. Doctor: Let me check your vitals. Your blood pressure is 140/90 and heart rate is 110.",
            "reference_soap": """
Subjective: 45-year-old patient presents with acute onset chest pain lasting 2 hours. Describes sharp, pleuritic chest pain that worsens with inspiration. Associated symptoms include shortness of breath and dizziness.

Objective: Vital signs: BP 140/90, HR 110. Patient appears anxious and in mild distress.

Assessment: Acute chest pain with pleuritic features. Differential diagnosis includes pulmonary embolism, pneumothorax, or musculoskeletal pain. Hypertension noted.

Plan: 1) EKG to rule out cardiac causes 2) Chest X-ray to evaluate for pneumothorax 3) D-dimer and CT-PA if PE suspected 4) Pain management 5) Monitor vital signs
"""
        },
        "diabetes": {
            "dialogue": "Doctor: What's the problem today? Patient: My blood sugar has been really high lately, around 300. Doctor: Are you taking your medication? Patient: I ran out last week and haven't refilled it. Doctor: Any increased thirst or urination? Patient: Yes, both. I'm also feeling very tired.",
            "reference_soap": """
Subjective: Patient reports elevated blood glucose levels around 300 mg/dL. Medication non-compliance due to running out of prescription one week ago. Endorses polyuria, polydipsia, and fatigue.

Objective: Patient appears dehydrated. Vital signs pending. Point-of-care glucose 298 mg/dL.

Assessment: Uncontrolled diabetes mellitus with hyperglycemia, likely due to medication non-compliance. Possible diabetic ketoacidosis to rule out.

Plan: 1) Check HbA1c, basic metabolic panel, ketones 2) Restart diabetes medications 3) Diabetes education on medication compliance 4) Follow-up in 1 week 5) Consider insulin if needed
"""
        }
    }

def analyze_soap_quality(generated_soap, reference_soap):
    """Analyze quality of generated SOAP note"""
    
    # Check for SOAP sections
    sections = ['subjective', 'objective', 'assessment', 'plan']
    found_sections = []
    
    generated_lower = generated_soap.lower()
    for section in sections:
        if section in generated_lower or section[0] + ':' in generated_lower:
            found_sections.append(section)
    
    # Check for medical terms
    medical_terms = [
        'patient', 'symptoms', 'vital signs', 'diagnosis', 'treatment', 
        'medication', 'blood pressure', 'heart rate', 'pain', 'fever'
    ]
    
    found_medical_terms = []
    for term in medical_terms:
        if term.lower() in generated_lower:
            found_medical_terms.append(term)
    
    # Calculate basic metrics
    word_count = len(generated_soap.split())
    sentence_count = len([s for s in generated_soap.split('.') if s.strip()])
    
    return {
        'sections_found': found_sections,
        'section_count': len(found_sections),
        'medical_terms': found_medical_terms,
        'medical_term_count': len(found_medical_terms),
        'word_count': word_count,
        'sentence_count': sentence_count,
        'completeness_score': len(found_sections) / 4.0  # 4 SOAP sections
    }

def main():
    """Main comparison function"""
    
    print("🏥 Detailed SOAP Note Generation Analysis")
    print("=" * 70)
    
    # Load models
    print("📦 Loading models...")
    model, tokenizer = load_models()
    
    # Initialize KG
    print("🕸️ Initializing knowledge graph...")
    kg_processor = KnowledgeGraphProcessor()
    
    # Get test cases
    test_cases = create_reference_soap_notes()
    
    for case_name, case_data in test_cases.items():
        dialogue = case_data["dialogue"]
        reference = case_data["reference_soap"]
        
        print(f"\n🔍 Case: {case_name.replace('_', ' ').title()}")
        print("-" * 70)
        print(f"Dialogue: {dialogue[:100]}...")
        
        # Generate with baseline
        print(f"\n🤖 Baseline Generation:")
        baseline_result = generate_detailed_soap(model, tokenizer, dialogue, use_kg=False)
        print(f"Generated: {baseline_result['generated_text']}")
        
        # Generate with KG enhancement
        print(f"\n🧠 KG-Enhanced Generation:")
        kg_result = generate_detailed_soap(model, tokenizer, dialogue, use_kg=True, kg_processor=kg_processor)
        print(f"Entities: {[e['text'] for e in kg_result['entities']]}")
        print(f"Related Concepts: {[c[1] for c in kg_result['related_concepts'][:3]]}")
        print(f"Generated: {kg_result['generated_text']}")
        
        # Analyze quality
        print(f"\n📊 Quality Analysis:")
        baseline_analysis = analyze_soap_quality(baseline_result['generated_text'], reference)
        kg_analysis = analyze_soap_quality(kg_result['generated_text'], reference)
        
        print(f"Baseline - Sections: {baseline_analysis['section_count']}/4, Medical terms: {baseline_analysis['medical_term_count']}, Words: {baseline_analysis['word_count']}")
        print(f"KG-Enhanced - Sections: {kg_analysis['section_count']}/4, Medical terms: {kg_analysis['medical_term_count']}, Words: {kg_analysis['word_count']}")
        
        # Show reference for comparison
        print(f"\n📋 Reference SOAP Note:")
        print(reference.strip())
        
        print("\n" + "=" * 70)
    
    # Knowledge Graph Analysis
    print(f"\n🕸️ Knowledge Graph Capabilities:")
    print("-" * 50)
    
    sample_entities = ["chest pain", "diabetes", "hypertension", "fever"]
    for entity in sample_entities:
        concepts = kg_processor.knowledge_graph.find_related_concepts(entity)
        print(f"{entity}: {[c[1] for c in concepts[:3]]}")
    
    print(f"\n💡 Key Insights:")
    print("1. Current model needs more training data and epochs for better output")
    print("2. KG enhancement adds medical context to prompts")
    print("3. Proper SOAP structure requires domain-specific fine-tuning")
    print("4. Knowledge graph helps with medical entity relationships")
    print("5. For production use, train on full dataset with 3-5 epochs")

if __name__ == "__main__":
    main()