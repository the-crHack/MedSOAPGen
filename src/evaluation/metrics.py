"""
Evaluation metrics for SOAP note generation
"""
import numpy as np
from rouge_score import rouge_scorer
from bert_score import score as bert_score
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from typing import List, Dict
import re

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

class SOAPEvaluator:
    def __init__(self):
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        self.smoothing = SmoothingFunction().method1
    
    def evaluate_predictions(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """Comprehensive evaluation of SOAP note predictions"""
        
        results = {}
        
        # ROUGE scores
        rouge_scores = self._compute_rouge(predictions, references)
        results.update(rouge_scores)
        
        # BLEU scores
        bleu_scores = self._compute_bleu(predictions, references)
        results.update(bleu_scores)
        
        # BERTScore
        bert_scores = self._compute_bert_score(predictions, references)
        results.update(bert_scores)
        
        # SOAP-specific metrics
        soap_scores = self._compute_soap_metrics(predictions, references)
        results.update(soap_scores)
        
        return results
    
    def _compute_rouge(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """Compute ROUGE scores"""
        rouge_scores = {'rouge1': [], 'rouge2': [], 'rougeL': []}
        
        for pred, ref in zip(predictions, references):
            scores = self.rouge_scorer.score(ref, pred)
            rouge_scores['rouge1'].append(scores['rouge1'].fmeasure)
            rouge_scores['rouge2'].append(scores['rouge2'].fmeasure)
            rouge_scores['rougeL'].append(scores['rougeL'].fmeasure)
        
        return {
            'rouge1': np.mean(rouge_scores['rouge1']),
            'rouge2': np.mean(rouge_scores['rouge2']),
            'rougeL': np.mean(rouge_scores['rougeL'])
        }
    
    def _compute_bleu(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """Compute BLEU scores"""
        bleu_scores = []
        
        for pred, ref in zip(predictions, references):
            pred_tokens = nltk.word_tokenize(pred.lower())
            ref_tokens = [nltk.word_tokenize(ref.lower())]
            
            bleu = sentence_bleu(ref_tokens, pred_tokens, smoothing_function=self.smoothing)
            bleu_scores.append(bleu)
        
        return {'bleu': np.mean(bleu_scores)}
    
    def _compute_bert_score(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """Compute BERTScore"""
        P, R, F1 = bert_score(predictions, references, lang="en", verbose=False)
        
        return {
            'bert_precision': P.mean().item(),
            'bert_recall': R.mean().item(),
            'bert_f1': F1.mean().item()
        }
    
    def _compute_soap_metrics(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """Compute SOAP-specific metrics"""
        
        # Extract SOAP sections from predictions and references
        pred_sections = [self._extract_soap_sections(pred) for pred in predictions]
        ref_sections = [self._extract_soap_sections(ref) for ref in references]
        
        section_scores = {}
        sections = ['subjective', 'objective', 'assessment', 'plan']
        
        for section in sections:
            pred_section_texts = [sections.get(section, '') for sections in pred_sections]
            ref_section_texts = [sections.get(section, '') for sections in ref_sections]
            
            # Compute ROUGE-L for each section
            section_rouge = []
            for pred_text, ref_text in zip(pred_section_texts, ref_section_texts):
                if ref_text.strip():  # Only evaluate if reference has content
                    score = self.rouge_scorer.score(ref_text, pred_text)
                    section_rouge.append(score['rougeL'].fmeasure)
            
            if section_rouge:
                section_scores[f'{section}_rouge'] = np.mean(section_rouge)
        
        # Section coverage (how many sections are present)
        coverage_scores = []
        for pred_sections_dict in pred_sections:
            present_sections = sum(1 for section in sections if pred_sections_dict.get(section, '').strip())
            coverage_scores.append(present_sections / len(sections))
        
        section_scores['section_coverage'] = np.mean(coverage_scores)
        
        return section_scores
    
    def _extract_soap_sections(self, text: str) -> Dict[str, str]:
        """Extract SOAP sections from generated text"""
        sections = {'subjective': '', 'objective': '', 'assessment': '', 'plan': ''}
        
        # Define patterns for section headers
        patterns = {
            'subjective': r'(?:subjective|s):\s*(.*?)(?=(?:objective|o):|(?:assessment|a):|(?:plan|p):|$)',
            'objective': r'(?:objective|o):\s*(.*?)(?=(?:assessment|a):|(?:plan|p):|$)',
            'assessment': r'(?:assessment|a):\s*(.*?)(?=(?:plan|p):|$)',
            'plan': r'(?:plan|p):\s*(.*?)$'
        }
        
        text_lower = text.lower()
        
        for section, pattern in patterns.items():
            match = re.search(pattern, text_lower, re.DOTALL | re.IGNORECASE)
            if match:
                sections[section] = match.group(1).strip()
        
        return sections

def evaluate_model_outputs(predictions_file: str, references_file: str) -> Dict[str, float]:
    """Evaluate model outputs from files"""
    
    with open(predictions_file, 'r') as f:
        predictions = [line.strip() for line in f.readlines()]
    
    with open(references_file, 'r') as f:
        references = [line.strip() for line in f.readlines()]
    
    evaluator = SOAPEvaluator()
    results = evaluator.evaluate_predictions(predictions, references)
    
    return results

if __name__ == "__main__":
    # Example usage
    predictions = [
        "Subjective: Patient reports chest pain. Objective: BP 120/80. Assessment: Possible angina. Plan: EKG ordered."
    ]
    references = [
        "Subjective: Patient complains of chest pain for 2 hours. Objective: Blood pressure 120/80, heart rate 72. Assessment: Suspected angina pectoris. Plan: Order EKG and cardiac enzymes."
    ]
    
    evaluator = SOAPEvaluator()
    results = evaluator.evaluate_predictions(predictions, references)
    
    for metric, score in results.items():
        print(f"{metric}: {score:.4f}")