"""
Medical Dialogue to SOAP Dataset Loader and Preprocessor
"""
import json
import pandas as pd
from typing import Dict, List, Tuple
from datasets import Dataset, load_dataset
import re

class MediSOAPLoader:
    def __init__(self, dataset_name: str = "omi-health/medical-dialogue-to-soap-summary"):
        self.dataset_name = dataset_name
        self.raw_dataset = None
        
    def load_dataset(self) -> Tuple[List[str], List[Dict]]:
        """Load medical dialogue to SOAP dataset from HuggingFace"""
        print(f"Loading dataset: {self.dataset_name}")
        
        # Load from HuggingFace
        self.raw_dataset = load_dataset(self.dataset_name)
        
        # Get train split (adjust if different splits available)
        if 'train' in self.raw_dataset:
            data = self.raw_dataset['train']
        else:
            # Use the first available split
            split_name = list(self.raw_dataset.keys())[0]
            data = self.raw_dataset[split_name]
            print(f"Using split: {split_name}")
        
        dialogues = []
        soap_notes = []
        
        for item in data:
            # Extract dialogue - adapt field names based on actual dataset structure
            dialogue = self._process_dialogue(item.get('dialogue', item.get('conversation', item.get('input', ''))))
            
            # Extract SOAP sections - adapt based on actual field names
            soap = self._extract_soap_from_item(item)
            
            dialogues.append(dialogue)
            soap_notes.append(soap)
            
        print(f"Loaded {len(dialogues)} dialogue-SOAP pairs")
        return dialogues, soap_notes
    
    def _extract_soap_from_item(self, item: Dict) -> Dict[str, str]:
        """Extract SOAP sections from dataset item"""
        soap = {'subjective': '', 'objective': '', 'assessment': '', 'plan': ''}
        
        # Try different possible field names
        if 'soap' in item:
            # Most common field name
            soap_text = item['soap']
            soap = self._parse_soap_text(soap_text)
        elif 'soap_note' in item:
            # If SOAP is in one field, parse it
            soap_text = item['soap_note']
            soap = self._parse_soap_text(soap_text)
        elif 'summary' in item:
            # If it's called summary
            soap_text = item['summary']
            soap = self._parse_soap_text(soap_text)
        else:
            # Try individual fields
            soap['subjective'] = item.get('subjective', item.get('S', ''))
            soap['objective'] = item.get('objective', item.get('O', ''))
            soap['assessment'] = item.get('assessment', item.get('A', ''))
            soap['plan'] = item.get('plan', item.get('P', ''))
        
        return soap
    
    def _parse_soap_text(self, soap_text: str) -> Dict[str, str]:
        """Parse SOAP sections from combined text"""
        sections = {'subjective': '', 'objective': '', 'assessment': '', 'plan': ''}
        
        # Define patterns for section headers
        patterns = {
            'subjective': r'(?:subjective|s):\s*(.*?)(?=(?:objective|o):|(?:assessment|a):|(?:plan|p):|$)',
            'objective': r'(?:objective|o):\s*(.*?)(?=(?:assessment|a):|(?:plan|p):|$)',
            'assessment': r'(?:assessment|a):\s*(.*?)(?=(?:plan|p):|$)',
            'plan': r'(?:plan|p):\s*(.*?)$'
        }
        
        soap_lower = soap_text.lower()
        
        for section, pattern in patterns.items():
            match = re.search(pattern, soap_lower, re.DOTALL | re.IGNORECASE)
            if match:
                sections[section] = match.group(1).strip()
        
        return sections
    
    def _process_dialogue(self, dialogue_text: str) -> str:
        """Clean and format dialogue text"""
        # Remove extra whitespace
        dialogue_text = re.sub(r'\s+', ' ', dialogue_text.strip())
        
        # Add speaker labels if missing
        if 'Doctor:' not in dialogue_text and 'Patient:' not in dialogue_text:
            # Simple heuristic - alternate speakers
            turns = dialogue_text.split('\n')
            formatted_turns = []
            for i, turn in enumerate(turns):
                if turn.strip():
                    speaker = 'Doctor:' if i % 2 == 0 else 'Patient:'
                    formatted_turns.append(f"{speaker} {turn.strip()}")
            dialogue_text = ' '.join(formatted_turns)
            
        return dialogue_text
    
    def create_huggingface_dataset(self, dialogues: List[str], soap_notes: List[Dict]) -> Dataset:
        """Convert to HuggingFace Dataset format"""
        # Combine SOAP sections into single target text
        targets = []
        for soap in soap_notes:
            target = f"Subjective: {soap['subjective']} "
            target += f"Objective: {soap['objective']} "
            target += f"Assessment: {soap['assessment']} "
            target += f"Plan: {soap['plan']}"
            targets.append(target)
        
        dataset_dict = {
            'dialogue': dialogues,
            'soap_note': targets,
            'subjective': [soap['subjective'] for soap in soap_notes],
            'objective': [soap['objective'] for soap in soap_notes],
            'assessment': [soap['assessment'] for soap in soap_notes],
            'plan': [soap['plan'] for soap in soap_notes]
        }
        
        return Dataset.from_dict(dataset_dict)

if __name__ == "__main__":
    # Example usage
    loader = MediSOAPLoader("data/medisoap.json")
    dialogues, soap_notes = loader.load_dataset()
    dataset = loader.create_huggingface_dataset(dialogues, soap_notes)
    print(f"Loaded {len(dataset)} examples")
    print("Sample:", dataset[0])