#!/usr/bin/env python3
"""
Train a better SOAP generation model with more data and epochs
"""
import sys
import os
sys.path.append('src')

import torch
from transformers import TrainingArguments, Trainer, DataCollatorForSeq2Seq
from models.baseline_models import get_baseline_model
from preprocessing.medisoap_loader import MediSOAPLoader

def train_better_baseline():
    """Train with more data and epochs for better SOAP generation"""
    
    print("🚀 Training Better SOAP Generation Model...")
    print("📊 Using more data and training epochs for quality output")
    
    # Load full dataset
    print("📦 Loading full dataset...")
    loader = MediSOAPLoader()
    dialogues, soap_notes = loader.load_dataset()
    dataset = loader.create_huggingface_dataset(dialogues, soap_notes)
    
    # Use more data (1000 examples instead of 100)
    dataset = dataset.select(range(min(1000, len(dataset))))
    print(f"Using {len(dataset)} examples for training")
    
    # Split dataset
    train_test = dataset.train_test_split(test_size=0.2, seed=42)
    train_val = train_test['train'].train_test_split(test_size=0.1, seed=42)
    
    train_dataset = train_val['train']
    val_dataset = train_val['test']
    test_dataset = train_test['test']
    
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    
    # Load model
    print("🤖 Loading T5 model...")
    model = get_baseline_model('t5')
    
    # Preprocess datasets
    train_dataset = train_dataset.map(
        model.preprocess_function,
        batched=True,
        remove_columns=train_dataset.column_names
    )
    
    val_dataset = val_dataset.map(
        model.preprocess_function,
        batched=True,
        remove_columns=val_dataset.column_names
    )
    
    # Data collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=model.tokenizer,
        model=model.model,
        padding=True
    )
    
    # Better training arguments - optimized for Mac
    training_args = TrainingArguments(
        output_dir="results/better_baseline",
        num_train_epochs=3,  # More epochs
        per_device_train_batch_size=2,  # Smaller batch to avoid memory issues
        per_device_eval_batch_size=2,
        warmup_steps=100,
        weight_decay=0.01,
        logging_dir="results/better_baseline/logs",
        logging_steps=50,
        eval_strategy="steps",
        eval_steps=100,
        save_steps=200,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        learning_rate=3e-5,  # Lower learning rate for stability
        fp16=False,
        use_cpu=True,  # Force CPU to avoid GPU memory issues
        report_to=[],
        gradient_accumulation_steps=4,  # Effective batch size = 8
        dataloader_num_workers=0,  # Reduce memory overhead
    )
    
    # Trainer
    trainer = Trainer(
        model=model.model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=model.tokenizer,
        data_collator=data_collator,
    )
    
    # Train
    print("🏋️ Training (this will take longer but produce better results)...")
    trainer.train()
    
    # Save model
    trainer.save_model()
    model.tokenizer.save_pretrained("results/better_baseline")
    
    print("✅ Better model training completed!")
    
    # Test generation with better parameters
    print("\n🧪 Testing improved generation...")
    model.model.to('cpu')
    
    test_dialogues = [
        "Doctor: What brings you in today? Patient: I have chest pain and shortness of breath.",
        "Doctor: How are you feeling? Patient: I have a fever and headache since yesterday.",
        "Doctor: What's the problem? Patient: My blood sugar is very high, around 300."
    ]
    
    for i, dialogue in enumerate(test_dialogues, 1):
        print(f"\n--- Test {i} ---")
        print(f"Input: {dialogue}")
        
        input_text = f"Generate SOAP note: {dialogue}"
        inputs = model.tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True)
        
        with torch.no_grad():
            outputs = model.model.generate(
                **inputs,
                max_length=400,  # Longer output
                min_length=100,  # Minimum length
                num_beams=4,
                early_stopping=True,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.2,
                length_penalty=1.0,
                no_repeat_ngram_size=2
            )
        
        generated_text = model.tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"Generated: {generated_text}")

if __name__ == "__main__":
    train_better_baseline()