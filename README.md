Project name: Test NER app for OPSWAT Data Science Role
Year 2026 - Viktor Becz

# Named Entity Recognition (NER) Fine-tuning Pipeline

A comprehensive pipeline for fine-tuning transformer models on Named Entity Recognition tasks using CoNLL-2003 dataset.

##  Overview

This project implements a complete NER pipeline that:
- Fine-tunes multiple transformer models (BERT, DistilBERT, RoBERTa)
- Compares against a pre-finetuned baseline
- Reports comprehensive metrics (precision, recall, F1-score)
- Demonstrates inference on custom sentences

##  Assignment Requirements Met

 **Use pretrained transformer model from Hugging Face**  
 **Fine-tune on annotated dataset (CoNLL-2003)**  
 **Predict named entities on test sentences**  
 **Report precision, recall, and F1-score**  
 **Baseline comparison with pre-finetuned model**  

##  Quick Start

### 1. Installation


# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt


### 2. Run Pipeline


python NER_Main_pipeline.py


This will:
1. Download CoNLL-2003 dataset
2. Train 3 models (BERT, DistilBERT, RoBERTa)
3. Evaluate on test set
4. Compare against pre-finetuned baseline
5. Run inference demo

##  Configuration

Edit `NERConfig` class in `NER_Main_pipeline.py`:


# Dataset size (set to None for full dataset)
TRAIN_SIZE = 1000          # Quick: 1000, Full: None
VALIDATION_SIZE = 500
TEST_SIZE = 500

# Training hyperparameters
BATCH_SIZE = 4             # Adjust based on GPU memory
NUM_EPOCHS = 3
LEARNING_RATE = 2e-5

# Models to train
MODELS = {
    'bert': 'bert-base-cased',
    'distilbert': 'distilbert-base-cased',
    'roberta': 'roberta-base'
}


##  Expected Results

With **1000 training samples**:
- Training time: ~5-10 min per model (on GPU)
- Expected F1-scores: 0.70-0.85 (depending on model)
- Baseline F1-score: ~0.90 (trained on full dataset)

With **full training set** (~14k samples):
- Training time: ~15-30 min per model (on GPU)
- Expected F1-scores: 0.88-0.92
- Should approach or exceed baseline performance

##  Output Structure

  
.
├── ner_models/              # Trained model checkpoints
│   ├── bert/
│   ├── distilbert/
│   └── roberta/
├── ner_results/            # Evaluation results
│   ├── final_results.json
│   └── model_comparison.png
└── ner_logs/               # Training logs
    └── experiment_log.txt
  

##  Model Comparison

| Model         | Parameters | Speed               | F1-Score (typical) |
|-------        |----------- |-------              |------------------- |
| DistilBERT    | 66M        | Fast                | 0.85-0.90          |
| BERT          | 110M       | Medium              | 0.88-0.91          |
| RoBERTa       | 125M       | Slower              | 0.89-0.92          |
| **Baseline** | 340M        | Fast (pre-trained)  | **~0.90**          |

##  Entity Types (CoNLL-2003)

- **PER**: Person names (e.g., "Tim Cook")
- **ORG**: Organizations (e.g., "Apple", "NATO")
- **LOC**: Locations (e.g., "Cupertino", "Berlin")
- **MISC**: Miscellaneous (e.g., "iPhone", "COVID-19")

##  Key Design Decisions

### 1. Token-Level Classification
- Uses `AutoModelForTokenClassification`
- Aligns labels with subword tokens (WordPiece/BPE)
- Sets `-100` for special tokens and subwords (ignored in loss)

### 2. Evaluation Metrics
- Uses `seqeval` library for entity-level metrics
- Reports per-entity-type performance
- Focuses on F1-score (harmonic mean of precision/recall)

### 3. Training Strategy
- Learning rate: 2e-5 (standard for transformers)
- Warmup: 10% of training steps
- Gradient accumulation: Effective batch size of 16
- Mixed precision (FP16) if GPU available

### 4. Baseline Comparison
- Pre-finetuned model: `dbmdz/bert-large-cased-finetuned-conll03-english`
- Shows what's achievable with full training
- Validates our approach

### Troubleshooting

### Out of Memory (OOM) Error
# Reduce batch size
BATCH_SIZE = 2  # or 1

# Or reduce max sequence length
MAX_LENGTH = 256


### Slow Training
# Use smaller dataset
TRAIN_SIZE = 500

# Use DistilBERT (faster)
MODELS = {'distilbert': 'distilbert-base-cased'}

# Enable FP16 (if GPU supports it)
FP16 = True


### Dependencies Issues
# Ensure Python 3.8+
python --version

# Update pip
pip install --upgrade pip

# Install with specific versions
pip install torch==2.0.0 transformers==4.30.0


##  Code Organization

The pipeline is organized into 7 modular chunks:

1. **Setup & Configuration** - Imports, config, utilities
2. **Data Loading** - CoNLL-2003 loading and exploration
3. **Preprocessing** - Tokenization and label alignment
4. **Training Infrastructure** - Model loading, trainer setup
5. **Training Execution** - Training loop for all models
6. **Evaluation** - Test set evaluation and metrics
7. **Inference Demo** - Prediction on custom sentences

##  Best Practices Implemented

 **Reproducibility**: Fixed random seeds  
 **Error Handling**: Try-catch blocks, graceful failures  
 **Logging**: Detailed experiment logs  
 **Documentation**: Comprehensive comments  
 **Modularity**: Reusable functions  
 **Efficiency**: Dynamic padding, gradient accumulation  
 **Validation**: Proper train/val/test splits  

##  References

- **CoNLL-2003 Paper**: [Tjong Kim Sang & De Meulder (2003)](https://aclanthology.org/W03-0419/)
- **BERT Paper**: [Devlin et al. (2019)](https://arxiv.org/abs/1810.04805)
- **Hugging Face Docs**: [NER Tutorial](https://huggingface.co/docs/transformers/tasks/token_classification)
- **seqeval**: [Entity-level evaluation](https://github.com/chakki-works/seqeval)

##  Contributing

Feel free to:
- Add more models (e.g., ELECTRA, ALBERT)
- Implement ensemble methods
- Add more datasets (e.g., OntoNotes)
- Improve visualizations

##  License

This project is for educational purposes (hiring assignment).

##  Author

Data Scientist Candidate Viktor Becz 


<<<<<<< HEAD
**Questions?** Check the inline comments in `NER_Main_pipeline.py` for detailed explanations of each function.
=======
**Questions?** Check the inline comments in `NER_Main_pipeline.py` for detailed explanations of each function.
>>>>>>> 71b6c24fac2829f93be343aece4491d2357897d5
