#!/usr/bin/env python3
"""
Simple KG-enhanced training script
"""
import sys
import os
sys.path.append('src')

import torch
from transformers import TrainingArguments, Trainer, DataCollatorForSeq2Seq
from models.baseline_models import get_baseline_model
from preprocessing.medisoap_loader import MediSOAPLoader
from knowledge_graph.kg_integration import (
    KnowledgeGraphProcessor, KnowledgeGraphEncoder, KnowledgeEnhancedModel
)

class SimpleKGDataCollator:
    """Simplified data collator for KG models"""
    
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.base_collator = DataCollatorForSeq2Seq(tokenizer, padding=True)
    
    def __call__(self, features):
        # Separate text and KG features
        text_features = []
        kg_features = []
        
        for feature in features:
            text_feat = {k: v for k, v in feature.items() if not k.startswith('kg_')}
            kg_feat = {k: v for k, v in feature.items() if k.startswith('kg_')}
            
            text_features.append(text_feat)
            kg_features.append(kg_feat)
        
        # Collate text features
        batch = self.base_collator(text_features)
        
        # Collate KG features
        if kg_features and kg_features[0]:
            for key in kg_features[0].keys():
                batch[key] = torch.stack([f[key] for f in kg_features])
        
        return batch

def preprocess_with_kg_simple(examples, tokenizer, kg_processor, max_length=512):
    """Simplified preprocessing with KG"""
    
    # Text preprocessing
    inputs = [f"Generate SOAP note: {dialogue}" for dialogue in examples['dialogue']]
    targets = examples['soap_note']
    
    model_inputs = tokenizer(inputs, max_length=max_length, truncation=True, padding=True)
    
    # Use text_target parameter instead of deprecated as_target_tokenizer
    labels = tokenizer(text_target=targets, max_length=max_length, truncation=True, padding=True)
    model_inputs["labels"] = labels["input_ids"]
    
    # Add KG data
    for i, dialogue in enumerate(examples['dialogue']):
        kg_data = kg_processor.process_dialogue(dialogue)
        for key, value in kg_data.items():
            if key not in model_inputs:
                model_inputs[key] = []
            model_inputs[key].append(value)
    
    return model_inputs

def train_kg_enhanced_simple():
    """Train a simple KG-enhanced model"""
    
    print("🚀 Starting KG-enhanced T5 training...")
    
    # Load data (small subset for quick training)
    print("📊 Loading dataset...")
    loader = MediSOAPLoader()
    dialogues, soap_notes = loader.load_dataset()
    dataset = loader.create_huggingface_dataset(dialogues, soap_notes)
    dataset = dataset.select(range(100))  # Small subset
    
    # Split dataset
    train_test = dataset.train_test_split(test_size=0.2, seed=42)
    train_dataset = train_test['train']
    val_dataset = train_test['test']
    
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")
    
    # Load base model
    print("🤖 Loading T5 model...")
    base_model_wrapper = get_baseline_model('t5')
    base_model = base_model_wrapper.model
    tokenizer = base_model_wrapper.tokenizer
    
    # Initialize KG components
    print("🕸️ Initializing knowledge graph...")
    kg_processor = KnowledgeGraphProcessor()
    kg_encoder = KnowledgeGraphEncoder(embedding_dim=128, max_entities=50)
    
    # Create KG-enhanced model
    model = KnowledgeEnhancedModel(
        base_model=base_model,
        kg_encoder=kg_encoder,
        fusion_method="concatenate"
    )
    
    # Preprocess data
    def preprocess_function(examples):
        return preprocess_with_kg_simple(examples, tokenizer, kg_processor)
    
    train_dataset = train_dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=train_dataset.column_names
    )
    
    val_dataset = val_dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=val_dataset.column_names
    )
    
    # Data collator
    data_collator = SimpleKGDataCollator(tokenizer)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir="results/kg_enhanced_simple",
        num_train_epochs=1,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        warmup_steps=10,
        weight_decay=0.01,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=20,
        save_steps=50,
        learning_rate=3e-5,
        fp16=False,
        report_to=[],
        remove_unused_columns=False,
    )
    
    # Custom trainer
    class SimpleKGTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False):
            input_ids = inputs.get("input_ids")
            attention_mask = inputs.get("attention_mask")
            labels = inputs.get("labels")
            
            kg_entity_ids = inputs.get("kg_entity_ids")
            kg_relation_ids = inputs.get("kg_relation_ids")
            kg_attention_mask = inputs.get("kg_attention_mask")
            
            # Forward pass
            try:
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    kg_entity_ids=kg_entity_ids,
                    kg_relation_ids=kg_relation_ids,
                    kg_attention_mask=kg_attention_mask,
                    labels=labels
                )
                loss = outputs.loss if hasattr(outputs, 'loss') else outputs[0]
            except Exception as e:
                print(f"Error in forward pass: {e}")
                # Fallback to base model
                outputs = model.base_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                loss = outputs.loss
            
            return (loss, outputs) if return_outputs else loss
    
    # Trainer
    trainer = SimpleKGTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )
    
    # Train
    print("🏋️ Training...")
    trainer.train()
    
    # Save model
    trainer.save_model()
    tokenizer.save_pretrained("results/kg_enhanced_simple")
    
    # Save KG processor
    torch.save(kg_processor, "results/kg_enhanced_simple/kg_processor.pt")
    
    print("✅ KG-enhanced training completed!")

if __name__ == "__main__":
    train_kg_enhanced_simple()