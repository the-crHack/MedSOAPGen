"""
Baseline Models for SOAP Note Generation
"""
import torch
from transformers import (
    T5ForConditionalGeneration, T5Tokenizer,
    BartForConditionalGeneration, BartTokenizer,
    AutoTokenizer, AutoModelForSeq2SeqLM,
    TrainingArguments, Trainer
)
from datasets import Dataset
from typing import Dict, List

class BaselineModel:
    def __init__(self, model_name: str, max_length: int = 512):
        self.model_name = model_name
        self.max_length = max_length
        self.tokenizer = None
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the specified model and tokenizer"""
        if 't5' in self.model_name.lower():
            self.tokenizer = T5Tokenizer.from_pretrained(self.model_name)
            self.model = T5ForConditionalGeneration.from_pretrained(self.model_name)
        elif 'bart' in self.model_name.lower():
            self.tokenizer = BartTokenizer.from_pretrained(self.model_name)
            self.model = BartForConditionalGeneration.from_pretrained(self.model_name)
        else:
            # For BioGPT and other models
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
            
        # Add special tokens if needed
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

class T5BaselineModel(BaselineModel):
    def __init__(self):
        super().__init__("t5-base")
    
    def preprocess_function(self, examples):
        """Preprocess data for T5"""
        inputs = [f"Generate SOAP note: {dialogue}" for dialogue in examples['dialogue']]
        targets = examples['soap_note']
        
        model_inputs = self.tokenizer(
            inputs, 
            max_length=self.max_length, 
            truncation=True, 
            padding=True
        )
        
        # Setup the tokenizer for targets
        with self.tokenizer.as_target_tokenizer():
            labels = self.tokenizer(
                targets, 
                max_length=self.max_length, 
                truncation=True, 
                padding=True
            )
        
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

class BioGPTModel(BaselineModel):
    def __init__(self):
        super().__init__("microsoft/biogpt")
    
    def preprocess_function(self, examples):
        """Preprocess data for BioGPT"""
        inputs = [f"Dialogue: {dialogue} SOAP Note:" for dialogue in examples['dialogue']]
        targets = examples['soap_note']
        
        model_inputs = self.tokenizer(
            inputs,
            max_length=self.max_length,
            truncation=True,
            padding=True
        )
        
        with self.tokenizer.as_target_tokenizer():
            labels = self.tokenizer(
                targets,
                max_length=self.max_length,
                truncation=True,
                padding=True
            )
        
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

class BARTModel(BaselineModel):
    def __init__(self):
        super().__init__("facebook/bart-base")
    
    def preprocess_function(self, examples):
        """Preprocess data for BART"""
        inputs = examples['dialogue']
        targets = examples['soap_note']
        
        model_inputs = self.tokenizer(
            inputs,
            max_length=self.max_length,
            truncation=True,
            padding=True
        )
        
        with self.tokenizer.as_target_tokenizer():
            labels = self.tokenizer(
                targets,
                max_length=self.max_length,
                truncation=True,
                padding=True
            )
        
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

def get_baseline_model(model_type: str):
    """Factory function to get baseline models"""
    models = {
        't5': T5BaselineModel,
        'biogpt': BioGPTModel,
        'bart': BARTModel
    }
    
    if model_type.lower() not in models:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return models[model_type.lower()]()

if __name__ == "__main__":
    # Test model loading
    model = get_baseline_model('t5')
    print(f"Loaded {model.model_name} successfully")