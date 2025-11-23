#!/usr/bin/env python3
"""
Test the better trained model directly
"""
import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer

def test_model():
    print("🧪 Testing Better Baseline Model")
    print("=" * 60)
    
    # Load model
    print("📦 Loading model from results/better_baseline...")
    model = T5ForConditionalGeneration.from_pretrained("results/better_baseline")
    tokenizer = T5Tokenizer.from_pretrained("results/better_baseline")
    model.to('cpu')
    model.eval()
    
    print("✅ Model loaded successfully!")
    
    # Test cases
    test_cases = [
        "Doctor: What brings you in today? Patient: I have chest pain and shortness of breath for 2 hours.",
        "Doctor: How are you feeling? Patient: I have fever and headache since yesterday.",
        "Doctor: What's the problem? Patient: My blood sugar is very high, around 300."
    ]
    
    for i, dialogue in enumerate(test_cases, 1):
        print(f"\n{'='*60}")
        print(f"Test Case {i}:")
        print(f"Input: {dialogue}")
        print("-" * 60)
        
        # Prepare input
        input_text = f"Generate SOAP note: {dialogue}"
        inputs = tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True)
        
        # Generate with good parameters
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=300,
                min_length=50,
                num_beams=4,
                early_stopping=True,
                no_repeat_ngram_size=2,
                length_penalty=1.0
            )
        
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"Generated SOAP Note:")
        print(generated_text)
        print(f"\nLength: {len(generated_text.split())} words")

if __name__ == "__main__":
    test_model()