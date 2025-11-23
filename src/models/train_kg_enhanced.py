"""
Training script for Knowledge Graph Enhanced Models
"""
import os
import torch
from transformers import (
    T5ForConditionalGeneration, T5Tokenizer,
    TrainingArguments, Trainer, DataCollatorForSeq2Seq
)
from datasets import Dataset
import wandb
from baseline_models import get_baseline_model
from ..preprocessing.medisoap_loader import MediSOAPLoader
from ..knowledge_graph.kg_integration import (
    KnowledgeGraphProcessor, KnowledgeGraphEncoder, KnowledgeEnhancedModel
)

class KGDataCollator:
    """Custom data collator for knowledge graph enhanced models"""
    
    def __init__(self, tokenizer, kg_processor):
        self.tokenizer = tokenizer
        self.kg_processor = kg_processor
        self.base_collator = DataCollatorForSeq2Seq(tokenizer, padding=True)
    
    def __call__(self, features):
        # Process text features with base collator
        text_features = []
        kg_features = []
        
        for feature in features:
            # Extract text features
            text_feat = {k: v for k, v in feature.items() 
                        if not k.startswith('kg_')}
            text_features.append(text_feat)
            
            # Extract KG features
            kg_feat = {k: v for k, v in feature.items() 
                      if k.startswith('kg_')}
            kg_features.append(kg_feat)
        
        # Collate text features
        batch = self.base_collator(text_features)
        
        # Collate KG features
        if kg_features and kg_features[0]:
            kg_batch = {}
            for key in kg_features[0].keys():
                kg_batch[key] = torch.stack([f[key] for f in kg_features])
            batch.update(kg_batch)
        
        return batch

def preprocess_with_kg(examples, tokenizer, kg_processor, max_length=512):
    """Preprocess examples with knowledge graph information"""
    
    # Standard text preprocessing
    inputs = [f"Generate SOAP note: {dialogue}" for dialogue in examples['dialogue']]
    targets = examples['soap_note']
    
    # Tokenize text
    model_inputs = tokenizer(
        inputs, 
        max_length=max_length, 
        truncation=True, 
        padding=True
    )
    
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            targets, 
            max_length=max_length, 
            truncation=True, 
            padding=True
        )
    
    model_inputs["labels"] = labels["input_ids"]
    
    # Process knowledge graph information
    kg_data_list = []
    for dialogue in examples['dialogue']:
        kg_data = kg_processor.process_dialogue(dialogue)
        kg_data_list.append(kg_data)
    
    # Add KG data to model inputs
    for key in kg_data_list[0].keys():
        model_inputs[key] = [kg_data[key] for kg_data in kg_data_list]
    
    return model_inputs

def train_kg_enhanced_model(
    base_model_type: str = 't5',
    data_path: str = None,
    output_dir: str = 'results/kg_enhanced',
    num_epochs: int = 3,
    batch_size: int = 4,  # Smaller batch size for KG models
    learning_rate: float = 3e-5,
    kg_embedding_dim: int = 128,
    fusion_method: str = "concatenate",
    use_wandb: bool = True
):
    """Train a knowledge graph enhanced model"""
    
    if use_wandb:
        wandb.init(
            project="soap-note-generation",
            name=f"kg-enhanced-{base_model_type}",
            config={
                "base_model": base_model_type,
                "epochs": num_epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "kg_embedding_dim": kg_embedding_dim,
                "fusion_method": fusion_method
            }
        )
    
    # Load data
    print("Loading dataset...")
    if data_path:
        loader = MediSOAPLoader(data_path)
    else:
        loader = MediSOAPLoader()  # Use HuggingFace dataset
    
    dialogues, soap_notes = loader.load_dataset()
    dataset = loader.create_huggingface_dataset(dialogues, soap_notes)
    
    # Split dataset
    train_test = dataset.train_test_split(test_size=0.2, seed=42)
    train_val = train_test['train'].train_test_split(test_size=0.1, seed=42)
    
    train_dataset = train_val['train']
    val_dataset = train_val['test']
    
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")
    
    # Load base model
    print(f"Loading base model: {base_model_type}")
    base_model_wrapper = get_baseline_model(base_model_type)
    base_model = base_model_wrapper.model
    tokenizer = base_model_wrapper.tokenizer
    
    # Initialize knowledge graph components
    print("Initializing knowledge graph components...")
    kg_processor = KnowledgeGraphProcessor()
    kg_encoder = KnowledgeGraphEncoder(
        embedding_dim=kg_embedding_dim,
        max_entities=50
    )
    
    # Create knowledge-enhanced model
    model = KnowledgeEnhancedModel(
        base_model=base_model,
        kg_encoder=kg_encoder,
        fusion_method=fusion_method
    )
    
    # Preprocess datasets with KG information
    print("Preprocessing data with knowledge graph...")
    
    def preprocess_function(examples):
        return preprocess_with_kg(examples, tokenizer, kg_processor)
    
    train_dataset = train_dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=train_dataset.column_names,
        desc="Processing train dataset"
    )
    
    val_dataset = val_dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=val_dataset.column_names,
        desc="Processing validation dataset"
    )
    
    # Custom data collator
    data_collator = KGDataCollator(tokenizer, kg_processor)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=f"{output_dir}/{base_model_type}",
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        warmup_steps=300,
        weight_decay=0.01,
        logging_dir=f"{output_dir}/{base_model_type}/logs",
        logging_steps=50,
        evaluation_strategy="steps",
        eval_steps=200,
        save_steps=500,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="wandb" if use_wandb else None,
        learning_rate=learning_rate,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=2,
        remove_unused_columns=False,  # Important for custom features
    )
    
    # Custom trainer for KG-enhanced model
    class KGTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False):
            """Custom loss computation for KG-enhanced model"""
            
            # Extract inputs
            input_ids = inputs.get("input_ids")
            attention_mask = inputs.get("attention_mask")
            labels = inputs.get("labels")
            
            # KG inputs
            kg_entity_ids = inputs.get("kg_entity_ids")
            kg_relation_ids = inputs.get("kg_relation_ids") 
            kg_attention_mask = inputs.get("kg_attention_mask")
            
            # Forward pass
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                kg_entity_ids=kg_entity_ids,
                kg_relation_ids=kg_relation_ids,
                kg_attention_mask=kg_attention_mask,
                labels=labels
            )
            
            loss = outputs.loss if hasattr(outputs, 'loss') else outputs[0]
            
            return (loss, outputs) if return_outputs else loss
    
    # Trainer
    trainer = KGTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )
    
    # Train
    print("Starting training...")
    trainer.train()
    
    # Save model
    trainer.save_model()
    tokenizer.save_pretrained(f"{output_dir}/{base_model_type}")
    
    # Save KG processor
    torch.save(kg_processor, f"{output_dir}/{base_model_type}/kg_processor.pt")
    
    print(f"Training completed! Model saved to {output_dir}/{base_model_type}")
    
    if use_wandb:
        wandb.finish()

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", default="t5", choices=["t5", "bart"])
    parser.add_argument("--data_path", default=None, help="Custom dataset path")
    parser.add_argument("--output_dir", default="results/kg_enhanced")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=3e-5)
    parser.add_argument("--kg_dim", type=int, default=128)
    parser.add_argument("--fusion_method", default="concatenate", choices=["concatenate", "attention"])
    parser.add_argument("--no_wandb", action="store_true")
    
    args = parser.parse_args()
    
    train_kg_enhanced_model(
        base_model_type=args.base_model,
        data_path=args.data_path,
        output_dir=args.output_dir,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        kg_embedding_dim=args.kg_dim,
        fusion_method=args.fusion_method,
        use_wandb=not args.no_wandb
    )