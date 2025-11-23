"""
Training script for baseline models
"""
import os
import torch
from transformers import TrainingArguments, Trainer, DataCollatorForSeq2Seq
from datasets import load_dataset
import wandb
from baseline_models import get_baseline_model
from ..preprocessing.medisoap_loader import MediSOAPLoader

def train_baseline_model(
    model_type: str = 't5',
    data_path: str = 'data/medisoap.json',
    output_dir: str = 'results/baseline',
    num_epochs: int = 3,
    batch_size: int = 8,
    learning_rate: float = 5e-5,
    use_wandb: bool = True
):
    """Train a baseline model on MediSOAP dataset"""
    
    # Initialize wandb if requested
    if use_wandb:
        wandb.init(
            project="soap-note-generation",
            name=f"baseline-{model_type}",
            config={
                "model_type": model_type,
                "epochs": num_epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate
            }
        )
    
    # Load data
    print("Loading MediSOAP dataset...")
    loader = MediSOAPLoader(data_path)
    dialogues, soap_notes = loader.load_dataset()
    dataset = loader.create_huggingface_dataset(dialogues, soap_notes)
    
    # Split dataset
    train_test = dataset.train_test_split(test_size=0.2, seed=42)
    train_val = train_test['train'].train_test_split(test_size=0.1, seed=42)
    
    train_dataset = train_val['train']
    val_dataset = train_val['test']
    test_dataset = train_test['test']
    
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    
    # Load model
    print(f"Loading {model_type} model...")
    model = get_baseline_model(model_type)
    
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
        output_dir=f"{output_dir}/{model_type}",
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        warmup_steps=500,
        weight_decay=0.01,
        logging_dir=f"{output_dir}/{model_type}/logs",
        logging_steps=100,
        evaluation_strategy="steps",
        eval_steps=500,
        save_steps=1000,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="wandb" if use_wandb else None,
        learning_rate=learning_rate,
        fp16=torch.cuda.is_available(),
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
    print("Starting training...")
    trainer.train()
    
    # Save model
    trainer.save_model()
    model.tokenizer.save_pretrained(f"{output_dir}/{model_type}")
    
    print(f"Training completed! Model saved to {output_dir}/{model_type}")
    
    if use_wandb:
        wandb.finish()

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", default="t5", choices=["t5", "biogpt", "bart"])
    parser.add_argument("--data_path", default="data/medisoap.json")
    parser.add_argument("--output_dir", default="results/baseline")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--no_wandb", action="store_true")
    
    args = parser.parse_args()
    
    train_baseline_model(
        model_type=args.model_type,
        data_path=args.data_path,
        output_dir=args.output_dir,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        use_wandb=not args.no_wandb
    )