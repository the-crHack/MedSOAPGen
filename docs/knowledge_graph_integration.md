# Knowledge Graph Integration Guide

## Overview

This guide explains how to integrate medical knowledge graphs (UMLS/SNOMED CT) into SOAP note generation models to improve factual accuracy and clinical reasoning.

## Architecture

### 1. Knowledge Graph Integration Approaches

#### A. Concatenation Method (Recommended for beginners)
```
[Dialogue Embedding] + [KG Embedding] → [Fused Representation] → [SOAP Generation]
```

**Pros:**
- Simple to implement
- Stable training
- Good baseline performance

**Cons:**
- Limited interaction between text and KG
- Fixed fusion strategy

#### B. Cross-Attention Method (Advanced)
```
[Dialogue] ←→ [KG Concepts] → [Attended Representation] → [SOAP Generation]
```

**Pros:**
- Dynamic attention between text and knowledge
- Better semantic integration
- More interpretable

**Cons:**
- More complex training
- Requires careful hyperparameter tuning

### 2. Knowledge Graph Processing Pipeline

```
Input Dialogue
    ↓
Medical Entity Extraction (scispaCy)
    ↓
Entity Linking to UMLS/SNOMED
    ↓
Subgraph Extraction (depth=2)
    ↓
Graph Embedding
    ↓
Fusion with Text Embeddings
    ↓
SOAP Note Generation
```

## Implementation Details

### 1. Medical Entity Extraction

```python
# Using scispaCy for medical NER
import spacy
nlp = spacy.load("en_core_sci_sm")

def extract_entities(text):
    doc = nlp(text)
    entities = []
    for ent in doc.ents:
        entities.append({
            'text': ent.text,
            'label': ent.label_,
            'cui': ent._.cui if hasattr(ent._, 'cui') else None
        })
    return entities
```

### 2. Knowledge Graph Subgraph Extraction

```python
def get_subgraph(entity_cui, max_depth=2):
    """Extract subgraph around entity"""
    subgraph_nodes = set([entity_cui])
    current_level = {entity_cui}
    
    for depth in range(max_depth):
        next_level = set()
        for node in current_level:
            neighbors = kg.neighbors(node)
            next_level.update(neighbors)
        
        subgraph_nodes.update(next_level)
        current_level = next_level
    
    return subgraph_nodes
```

### 3. Graph Embedding Strategies

#### Option A: Node2Vec Embeddings
```python
from node2vec import Node2Vec

# Generate walks and train embeddings
node2vec = Node2Vec(graph, dimensions=128, walk_length=30, num_walks=200)
model = node2vec.fit(window=10, min_count=1)
```

#### Option B: Graph Neural Networks
```python
import torch.nn as nn
from torch_geometric.nn import GCNConv

class GraphEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
    
    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = self.conv2(x, edge_index)
        return x
```

### 4. Fusion Mechanisms

#### Concatenation Fusion
```python
def concatenate_fusion(text_emb, kg_emb):
    # Expand KG embedding to match text sequence length
    kg_expanded = kg_emb.unsqueeze(1).expand(-1, text_emb.size(1), -1)
    
    # Concatenate and project
    fused = torch.cat([text_emb, kg_expanded], dim=-1)
    return self.fusion_layer(fused)
```

#### Attention Fusion
```python
def attention_fusion(text_emb, kg_emb):
    # Cross-attention between text and KG
    attended, _ = self.cross_attention(
        query=text_emb,
        key=kg_emb.unsqueeze(1),
        value=kg_emb.unsqueeze(1)
    )
    return attended
```

## Training Strategy

### 1. Progressive Training (Recommended)

```python
# Stage 1: Train base model without KG
train_baseline_model(model, text_data, epochs=3)

# Stage 2: Freeze base model, train KG components
freeze_base_model(model)
train_kg_components(model, kg_data, epochs=2)

# Stage 3: Fine-tune entire model
unfreeze_all(model)
train_full_model(model, combined_data, epochs=1, lr=1e-5)
```

### 2. Loss Functions

#### Standard Cross-Entropy + KG Regularization
```python
def compute_loss(predictions, targets, kg_embeddings):
    # Standard generation loss
    gen_loss = F.cross_entropy(predictions, targets)
    
    # KG consistency loss (optional)
    kg_loss = compute_kg_consistency_loss(kg_embeddings)
    
    return gen_loss + 0.1 * kg_loss
```

## Evaluation Metrics

### 1. Standard Metrics
- ROUGE-L (lexical overlap)
- BERTScore (semantic similarity)
- BLEU (n-gram precision)

### 2. Knowledge-Grounded Metrics
- **Entity Accuracy**: Percentage of correctly mentioned medical entities
- **Relation Accuracy**: Correctness of entity relationships
- **Factual Consistency**: Alignment with medical knowledge base

### 3. SOAP-Specific Metrics
- **Section Completeness**: All SOAP sections present
- **Clinical Coherence**: Logical flow between sections
- **Diagnostic Accuracy**: Correctness of assessment and plan

## Best Practices

### 1. Data Preprocessing
- **Entity Normalization**: Map variations to canonical forms
- **Relation Filtering**: Keep only clinically relevant relations
- **Subgraph Pruning**: Limit to most relevant concepts (depth ≤ 2)

### 2. Model Architecture
- **Start Simple**: Begin with concatenation fusion
- **Gradual Complexity**: Add attention mechanisms incrementally
- **Regularization**: Use dropout and weight decay

### 3. Training Tips
- **Smaller Batch Sizes**: KG models require more memory
- **Lower Learning Rates**: Start with 1e-5 for KG components
- **Gradient Clipping**: Prevent exploding gradients
- **Early Stopping**: Monitor validation loss carefully

### 4. Debugging
- **Attention Visualization**: Check if model attends to relevant concepts
- **Ablation Studies**: Compare with/without KG components
- **Error Analysis**: Categorize failure modes

## Common Issues and Solutions

### 1. Memory Issues
**Problem**: KG integration increases memory usage
**Solutions:**
- Reduce batch size
- Use gradient checkpointing
- Implement dynamic batching

### 2. Training Instability
**Problem**: Loss oscillations or divergence
**Solutions:**
- Lower learning rate for KG components
- Use gradient clipping
- Add regularization

### 3. Poor KG Utilization
**Problem**: Model ignores KG information
**Solutions:**
- Increase KG loss weight
- Use attention visualization
- Implement KG-specific objectives

## Example Usage

```bash
# Train baseline model first
python src/models/train_baseline.py --model_type t5 --epochs 3

# Train KG-enhanced model
python src/models/train_kg_enhanced.py \
    --base_model t5 \
    --fusion_method concatenate \
    --kg_dim 128 \
    --epochs 3 \
    --batch_size 4

# Evaluate with KG-aware metrics
python src/evaluation/evaluate_kg_model.py \
    --model_path results/kg_enhanced/t5 \
    --test_data data/test.json
```

## Future Enhancements

1. **Multi-Modal KG**: Integrate images, lab results
2. **Dynamic KG**: Update knowledge during inference
3. **Personalized KG**: Patient-specific knowledge graphs
4. **Hierarchical Attention**: Multi-level KG integration
5. **Causal Reasoning**: Incorporate causal medical knowledge