"""
Knowledge Graph Integration for SOAP Note Generation
"""
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional
import numpy as np
from transformers import AutoTokenizer
import networkx as nx
import json
import re

class MedicalEntityExtractor:
    """Extract medical entities from dialogue text"""
    
    def __init__(self):
        # Initialize with scispacy or other medical NER
        try:
            import spacy
            # Load scispacy model
            self.nlp = spacy.load("en_core_sci_sm")
        except:
            print("Warning: scispacy not available. Using basic entity extraction.")
            self.nlp = None
    
    def extract_entities(self, text: str) -> List[Dict[str, str]]:
        """Extract medical entities from text"""
        entities = []
        
        if self.nlp:
            doc = self.nlp(text)
            for ent in doc.ents:
                entities.append({
                    'text': ent.text,
                    'label': ent.label_,
                    'start': ent.start_char,
                    'end': ent.end_char
                })
        else:
            # Fallback: simple medical term detection
            medical_terms = self._extract_basic_medical_terms(text)
            entities = [{'text': term, 'label': 'MEDICAL', 'start': 0, 'end': len(term)} 
                       for term in medical_terms]
        
        return entities
    
    def _extract_basic_medical_terms(self, text: str) -> List[str]:
        """Basic medical term extraction as fallback"""
        # Simple patterns for common medical terms
        patterns = [
            r'\b(?:pain|ache|fever|nausea|vomiting|headache|fatigue)\b',
            r'\b(?:blood pressure|heart rate|temperature|weight)\b',
            r'\b(?:diabetes|hypertension|asthma|pneumonia|infection)\b',
            r'\b(?:medication|prescription|treatment|therapy)\b'
        ]
        
        terms = []
        for pattern in patterns:
            matches = re.findall(pattern, text.lower())
            terms.extend(matches)
        
        return list(set(terms))

class UMLSKnowledgeGraph:
    """UMLS Knowledge Graph interface"""
    
    def __init__(self, umls_data_path: Optional[str] = None):
        self.graph = nx.DiGraph()
        self.concept_to_cui = {}
        self.cui_to_concept = {}
        
        if umls_data_path:
            self._load_umls_data(umls_data_path)
        else:
            self._create_sample_kg()
    
    def _create_sample_kg(self):
        """Create a sample medical knowledge graph for demonstration"""
        # Sample medical concepts and relations
        concepts = [
            ("C0008031", "chest pain"),
            ("C0002962", "angina"),
            ("C0027051", "myocardial infarction"),
            ("C0013798", "electrocardiogram"),
            ("C0004238", "atrial fibrillation"),
            ("C0020538", "hypertension"),
            ("C0011849", "diabetes mellitus"),
            ("C0004096", "asthma"),
            ("C0030193", "pain"),
            ("C0015967", "fever")
        ]
        
        # Add concepts to graph
        for cui, concept in concepts:
            self.graph.add_node(cui, concept=concept)
            self.concept_to_cui[concept.lower()] = cui
            self.cui_to_concept[cui] = concept
        
        # Add relations (simplified)
        relations = [
            ("C0008031", "C0002962", "may_be_caused_by"),
            ("C0008031", "C0027051", "may_be_caused_by"),
            ("C0002962", "C0013798", "diagnosed_with"),
            ("C0027051", "C0013798", "diagnosed_with"),
            ("C0020538", "C0008031", "may_cause"),
            ("C0011849", "C0020538", "associated_with")
        ]
        
        for source, target, relation in relations:
            self.graph.add_edge(source, target, relation=relation)
    
    def _load_umls_data(self, data_path: str):
        """Load UMLS data from file"""
        # Implement UMLS data loading
        # This would load actual UMLS concepts and relations
        pass
    
    def find_related_concepts(self, entity_text: str, max_depth: int = 2) -> List[Tuple[str, str, int]]:
        """Find related concepts in the knowledge graph"""
        entity_lower = entity_text.lower()
        
        # Find matching CUI
        cui = None
        for concept, concept_cui in self.concept_to_cui.items():
            if concept in entity_lower or entity_lower in concept:
                cui = concept_cui
                break
        
        if not cui or cui not in self.graph:
            return []
        
        # Get related concepts within max_depth
        related = []
        visited = set()
        
        def dfs(current_cui, depth):
            if depth > max_depth or current_cui in visited:
                return
            
            visited.add(current_cui)
            
            # Add neighbors
            for neighbor in self.graph.neighbors(current_cui):
                if neighbor not in visited:
                    relation = self.graph[current_cui][neighbor].get('relation', 'related_to')
                    concept = self.cui_to_concept.get(neighbor, neighbor)
                    related.append((neighbor, concept, depth + 1))
                    dfs(neighbor, depth + 1)
        
        dfs(cui, 0)
        return related

class KnowledgeGraphEncoder(nn.Module):
    """Encode knowledge graph information for model input"""
    
    def __init__(self, embedding_dim: int = 128, max_entities: int = 50):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.max_entities = max_entities
        
        # Entity and relation embeddings
        self.entity_embedding = nn.Embedding(10000, embedding_dim)  # Adjust vocab size
        self.relation_embedding = nn.Embedding(100, embedding_dim)
        
        # Graph attention
        self.attention = nn.MultiheadAttention(embedding_dim, num_heads=4)
        
        # Output projection
        self.output_proj = nn.Linear(embedding_dim, embedding_dim)
    
    def forward(self, entity_ids: torch.Tensor, relation_ids: torch.Tensor, 
                attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            entity_ids: [batch_size, max_entities]
            relation_ids: [batch_size, max_entities, max_entities] 
            attention_mask: [batch_size, max_entities]
        """
        batch_size, seq_len = entity_ids.shape
        
        # Get entity embeddings
        entity_emb = self.entity_embedding(entity_ids)  # [batch, max_entities, dim]
        
        # Apply attention
        entity_emb = entity_emb.transpose(0, 1)  # [max_entities, batch, dim]
        attended, _ = self.attention(entity_emb, entity_emb, entity_emb, 
                                   key_padding_mask=~attention_mask.bool())
        attended = attended.transpose(0, 1)  # [batch, max_entities, dim]
        
        # Pool to single representation
        # Masked average pooling
        mask_expanded = attention_mask.unsqueeze(-1).expand_as(attended)
        attended_masked = attended * mask_expanded
        kg_representation = attended_masked.sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)
        
        return self.output_proj(kg_representation)

class KnowledgeEnhancedModel(nn.Module):
    """Base class for knowledge-enhanced SOAP generation models"""
    
    def __init__(self, base_model, kg_encoder: KnowledgeGraphEncoder, 
                 fusion_method: str = "concatenate"):
        super().__init__()
        self.base_model = base_model
        self.kg_encoder = kg_encoder
        self.fusion_method = fusion_method
        
        # Fusion layers
        if fusion_method == "concatenate":
            self.fusion_layer = nn.Linear(
                base_model.config.hidden_size + kg_encoder.embedding_dim,
                base_model.config.hidden_size
            )
        elif fusion_method == "attention":
            self.cross_attention = nn.MultiheadAttention(
                base_model.config.hidden_size, num_heads=8
            )
    
    def forward(self, input_ids, attention_mask, kg_entity_ids, kg_relation_ids, 
                kg_attention_mask, labels=None):
        """Forward pass with knowledge graph integration"""
        
        # Get base model representations
        if hasattr(self.base_model, 'encoder'):
            # For T5-like models
            encoder_outputs = self.base_model.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            hidden_states = encoder_outputs.last_hidden_state
        else:
            # For other models
            outputs = self.base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True
            )
            hidden_states = outputs.hidden_states[-1]
        
        # Get knowledge graph representation
        kg_representation = self.kg_encoder(kg_entity_ids, kg_relation_ids, kg_attention_mask)
        
        # Fuse representations
        if self.fusion_method == "concatenate":
            # Expand KG representation to match sequence length
            batch_size, seq_len, hidden_dim = hidden_states.shape
            kg_expanded = kg_representation.unsqueeze(1).expand(-1, seq_len, -1)
            
            # Concatenate and project
            fused = torch.cat([hidden_states, kg_expanded], dim=-1)
            fused_hidden = self.fusion_layer(fused)
            
        elif self.fusion_method == "attention":
            # Cross-attention between text and KG
            kg_expanded = kg_representation.unsqueeze(1)  # [batch, 1, dim]
            
            attended, _ = self.cross_attention(
                hidden_states.transpose(0, 1),  # [seq, batch, dim]
                kg_expanded.transpose(0, 1),    # [1, batch, dim]
                kg_expanded.transpose(0, 1)
            )
            fused_hidden = attended.transpose(0, 1)  # [batch, seq, dim]
        
        # Generate output with fused representations
        if labels is not None:
            # Training mode
            if hasattr(self.base_model, 'decoder'):
                # For seq2seq models
                decoder_outputs = self.base_model.decoder(
                    input_ids=labels,
                    encoder_hidden_states=fused_hidden,
                    encoder_attention_mask=attention_mask
                )
                return decoder_outputs
            else:
                # For causal LM models
                return self.base_model(
                    inputs_embeds=fused_hidden,
                    attention_mask=attention_mask,
                    labels=labels
                )
        else:
            # Inference mode
            return self.base_model.generate(
                inputs_embeds=fused_hidden,
                attention_mask=attention_mask,
                max_length=256,
                num_beams=4,
                early_stopping=True
            )

class KnowledgeGraphProcessor:
    """Process dialogues to extract and encode knowledge graph information"""
    
    def __init__(self):
        self.entity_extractor = MedicalEntityExtractor()
        self.knowledge_graph = UMLSKnowledgeGraph()
        
        # Create entity and relation vocabularies
        self.entity_to_id = {"[PAD]": 0, "[UNK]": 1}
        self.relation_to_id = {"[PAD]": 0, "[UNK]": 1, "related_to": 2}
        
    def process_dialogue(self, dialogue: str, max_entities: int = 50) -> Dict[str, torch.Tensor]:
        """Process dialogue to extract KG information"""
        
        # Extract entities
        entities = self.entity_extractor.extract_entities(dialogue)
        
        # Get related concepts from KG
        all_concepts = []
        for entity in entities:
            related = self.knowledge_graph.find_related_concepts(entity['text'])
            all_concepts.extend(related)
        
        # Convert to IDs
        entity_ids = []
        for cui, concept, depth in all_concepts[:max_entities]:
            if concept not in self.entity_to_id:
                self.entity_to_id[concept] = len(self.entity_to_id)
            entity_ids.append(self.entity_to_id[concept])
        
        # Pad to max_entities
        while len(entity_ids) < max_entities:
            entity_ids.append(0)  # PAD token
        
        # Create attention mask
        attention_mask = [1] * min(len(all_concepts), max_entities) + [0] * max(0, max_entities - len(all_concepts))
        
        # Simple relation matrix (all connected for now)
        relation_ids = [[2 if i != j and attention_mask[i] and attention_mask[j] else 0 
                        for j in range(max_entities)] for i in range(max_entities)]
        
        return {
            'kg_entity_ids': torch.tensor(entity_ids[:max_entities]),
            'kg_relation_ids': torch.tensor(relation_ids),
            'kg_attention_mask': torch.tensor(attention_mask)
        }

if __name__ == "__main__":
    # Test the knowledge graph integration
    processor = KnowledgeGraphProcessor()
    
    sample_dialogue = "Patient reports chest pain and shortness of breath. Doctor orders EKG."
    kg_data = processor.process_dialogue(sample_dialogue)
    
    print("KG Entity IDs shape:", kg_data['kg_entity_ids'].shape)
    print("KG Attention Mask:", kg_data['kg_attention_mask'][:10])
    print("Sample entities found:", len(processor.entity_extractor.extract_entities(sample_dialogue)))