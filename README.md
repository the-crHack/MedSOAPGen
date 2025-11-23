# Medical SOAP Note Generation with Knowledge Graphs

## Project Overview
Automated generation of SOAP notes from doctor-patient dialogues using LLMs enhanced with medical knowledge graphs (UMLS/SNOMED CT).

## Dataset
- **Primary**: MediSOAP Dataset
- **Backup**: ACI-Bench for additional evaluation

## Models
### Baseline Models
1. T5-base (fine-tuned)
2. BioGPT 
3. BART-base
4. Clinical-BERT + T5

### Knowledge-Enhanced Models
- T5 + UMLS integration
- BioGPT + SNOMED CT
- Graph-augmented attention mechanisms

## Project Structure
```
├── data/                   # Dataset storage
├── src/                    # Source code
│   ├── models/            # Model implementations
│   ├── preprocessing/     # Data preprocessing
│   ├── evaluation/        # Evaluation metrics
│   └── knowledge_graph/   # KG integration
├── notebooks/             # Jupyter notebooks for experiments
├── configs/               # Configuration files
└── results/               # Output and results
```

## Setup
1. Install dependencies: `pip install -r requirements.txt`
2. Download MediSOAP dataset
3. Run preprocessing: `python src/preprocessing/prepare_data.py`
4. Train baseline: `python src/models/train_baseline.py`