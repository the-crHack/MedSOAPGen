#!/usr/bin/env python3
"""
Simple training script without wandb dependencies
"""
import sys
import os
sys.path.append('src')

import torch
from transformers import TrainingArguments, Trainer, DataCollatorForSeq2Seq
from models.baseline_models import get_baseline_model
from preprocessing.medisoap_loader import MediSOAPLoader

def train_simple_baseline():
    """Train a simple T5 baseline model"""
    
    print("🚀 Starting simple T5 baseline training...")
    
    # Load data
    print("📊 Loading dataset...")
    loader = MediSOAPLoader()
    dialogues, soap_notes = loader.load_dataset()
    dataset = loader.create_huggingface_dataset(dialogues, soap_notes)
    
    # Take a small subset for quick training
    dataset = dataset.select(range(100))  # Just 100 examples for quick test
    
    # Split dataset
    train_test = dataset.train_test_split(test_size=0.2, seed=42)
    train_dataset = train_test['train']
    val_dataset = train_test['test']
    
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")
    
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
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir="results/simple_baseline",
        num_train_epochs=1,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        warmup_steps=10,
        weight_decay=0.01,
        logging_dir="results/simple_baseline/logs",
        logging_steps=10,
        eval_strategy="steps",  # Updated parameter name
        eval_steps=20,
        save_steps=50,
        save_total_limit=1,
        learning_rate=5e-5,
        fp16=False,  # Disable for compatibility
        report_to=[],  # No wandb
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
    print("🏋️ Training...")
    trainer.train()
    
    # Save model
    trainer.save_model()
    model.tokenizer.save_pretrained("results/simple_baseline")
    
    print("✅ Training completed! Model saved to results/simple_baseline")
    
    # Test generation
    print("\n🧪 Testing generation...")
    sample_input = "Generate SOAP note: Doctor: What brings you in today? Patient: I have chest pain."
    
    # Move model to CPU for inference to avoid MPS issues
    model.model.to('cpu')
    
    inputs = model.tokenizer(sample_input, return_tensors="pt", max_length=512, truncation=True)
    
    with torch.no_grad():
        outputs = model.model.generate(
            **inputs,
            max_length=256,
            num_beams=2,
            early_stopping=True,
            do_sample=False
        )
    
    generated_text = model.tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"Generated SOAP note: {generated_text}")

if __name__ == "__main__":
    train_simple_baseline()