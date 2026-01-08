#
# Named Entity Recognition (NER) Fine-tuning Pipeline for OPSWAT Test Assignment
#===================================================
# Dataset: CoNLL-2003
# Models: BERT, DistilBERT, RoBERTa + Pre-finetuned baseline
# Author: Viktor Becz
# Date: 2026-01-08 - 01-10

# This script sets up a comprehensive NER fine-tuning pipeline using Hugging Face Transformers.
# It includes configuration management, data loading, exploration, preprocessing with tokenization and label alignment,
# and prepares for model training and evaluation.
# Parts:
# 1. Setup & Imports
# 2. Data Loading & Exploration (show dataset statistics)
# 3. Data Preprocessing (tokenization + label alignment)
# 4. Model Training Function (modular, reusable for all 3 models)
# 5. Evaluation Function (comprehensive metrics)
# 6. Training Loop (train each model)
# 7. Baseline Comparison (evaluate pre-finetuned model)
# 8. Inference Demo (predict on custom sentences)
# 9. Results Comparison Table


# ============================================================================
# IMPORTS
# ============================================================================

import os
import json
import time
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Core ML Libraries
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW

# Hugging Face
from datasets import load_dataset, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    get_linear_schedule_with_warmup,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification
)

# Evaluation
from seqeval.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score
)

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Set seeds for reproducibility
import random
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42)

# ============================================================================
# CONFIGURATION
# ============================================================================

class NERConfig:
    # ===========================================================================
    #Centralized configuration for NER pipeline.
    #Easily adjustable for different experiments.
    # ===========================================================================
    
    # ========== DATASET SETTINGS ==========
    DATASET_NAME = "conll2003"
    
    # Dataset size selectors (adjust these for experimentation)
    # Set to None to use full dataset
    TRAIN_SIZE = 1000          # Number of training samples (None = full)
    VALIDATION_SIZE = 500      # Number of validation samples (None = full)
    TEST_SIZE = 500            # Number of test samples (None = full)
    
    # ========== MODEL SETTINGS ==========
    MODELS = {
        'bert': 'bert-base-cased',
        'distilbert': 'distilbert-base-cased',
        'roberta': 'roberta-base'
    }
    
    # Pre-finetuned baseline model
    BASELINE_MODEL = 'dbmdz/bert-large-cased-finetuned-conll03-english'
    
    # ========== TRAINING HYPERPARAMETERS ==========
    LEARNING_RATE = 2e-5
    BATCH_SIZE = 4                    # As baseline due to limited GPU memory on laptop
    NUM_EPOCHS = 3
    WEIGHT_DECAY = 0.01
    WARMUP_RATIO = 0.1                # 10% warmup steps
    MAX_LENGTH = 512                  # Maximum sequence length (BERT limit)
    
    # ========== OPTIMIZATION SETTINGS ==========
    GRADIENT_ACCUMULATION_STEPS = 4   # Effective batch size = 4 * 4 = 16
    FP16 = torch.cuda.is_available()  # Use mixed precision if GPU available
    
    # ========== EVALUATION SETTINGS ==========
    EVAL_STRATEGY = "epoch"           # Evaluate after each epoch
    SAVE_STRATEGY = "epoch"           # Save checkpoint after each epoch
    LOGGING_STEPS = 50
    
    # ========== PATHS ==========
    OUTPUT_DIR = "./ner_models"
    RESULTS_DIR = "./ner_results"
    LOGS_DIR = "./ner_logs"
    
    # ========== DEVICE SETTINGS ==========
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # ========== ENTITY LABELS (CoNLL-2003) ==========
    # IOB2 format: B-X (Begin), I-X (Inside), O (Outside)
    # UPDATED: Use correct dataset name
    DATASET_NAME = "lhoestq/conll2003"  # Changed from "conll2003"
    
    # Labels (CoNLL-2003 IOB2 format)
    # Dataset label mapping (lhoestq/conll2003 format)
    DATASET_ID2LABEL = {
        0: "O",
        1: "B-PER",
        2: "I-PER",
        3: "B-ORG",
        4: "I-ORG",
        5: "B-LOC",
        6: "I-LOC",
        7: "B-MISC",
        8: "I-MISC",
    }
    
    LABEL_LIST = list(DATASET_ID2LABEL.values())
    NUM_LABELS = len(LABEL_LIST)
    LABEL2ID = {label: i for i, label in enumerate(LABEL_LIST)}
    ID2LABEL = {i: label for i, label in enumerate(LABEL_LIST)}
    
    @classmethod
    def display_config(cls):
        """Display current configuration settings."""
        print("=" * 70)
        print("NER PIPELINE CONFIGURATION")
        print("=" * 70)
        print(f"\n DATASET SETTINGS:")
        print(f"  - Dataset: {cls.DATASET_NAME}")
        print(f"  - Train size: {cls.TRAIN_SIZE if cls.TRAIN_SIZE else 'FULL (~14k)'}")
        print(f"  - Validation size: {cls.VALIDATION_SIZE if cls.VALIDATION_SIZE else 'FULL (~3.3k)'}")
        print(f"  - Test size: {cls.TEST_SIZE if cls.TEST_SIZE else 'FULL (~3.5k)'}")
        
        print(f"\n MODELS TO TRAIN:")
        for name, model_id in cls.MODELS.items():
            print(f"  - {name}: {model_id}")
        print(f"  - Baseline (pre-finetuned): {cls.BASELINE_MODEL}")
        
        print(f"\n  TRAINING HYPERPARAMETERS:")
        print(f"  - Learning rate: {cls.LEARNING_RATE}")
        print(f"  - Batch size: {cls.BATCH_SIZE}")
        print(f"  - Gradient accumulation: {cls.GRADIENT_ACCUMULATION_STEPS}")
        print(f"  - Effective batch size: {cls.BATCH_SIZE * cls.GRADIENT_ACCUMULATION_STEPS}")
        print(f"  - Epochs: {cls.NUM_EPOCHS}")
        print(f"  - Weight decay: {cls.WEIGHT_DECAY}")
        print(f"  - Warmup ratio: {cls.WARMUP_RATIO}")
        print(f"  - Max sequence length: {cls.MAX_LENGTH}")
        print(f"  - Mixed precision (FP16): {cls.FP16}")
        
        print(f"\n ENTITY TYPES (CoNLL-2003):")
        print(f"  - PER (Person), ORG (Organization), LOC (Location), MISC (Miscellaneous)")
        print(f"  - Total labels: {cls.NUM_LABELS} (including IOB2 tags)")
        
        print(f"\n DEVICE:")
        print(f"  - Using: {cls.DEVICE}")
        if torch.cuda.is_available():
            print(f"  - GPU: {torch.cuda.get_device_name(0)}")
            print(f"  - Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        
        print("\n" + "=" * 70)

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def create_directories():
    """Create necessary directories for outputs."""
    os.makedirs(NERConfig.OUTPUT_DIR, exist_ok=True)
    os.makedirs(NERConfig.RESULTS_DIR, exist_ok=True)
    os.makedirs(NERConfig.LOGS_DIR, exist_ok=True)
    print(f" Created directories: {NERConfig.OUTPUT_DIR}, {NERConfig.RESULTS_DIR}, {NERConfig.LOGS_DIR}")

def log_experiment(message: str, filename: str = "experiment_log.txt"):
    """Log experiment details to file."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_path = os.path.join(NERConfig.LOGS_DIR, filename)
    with open(log_path, 'a') as f:
        f.write(f"[{timestamp}] {message}\n")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("\n" + "_" * 35)
    print("NER FINE-TUNING PIPELINE - INITIALIZATION")
    print("_" * 35 + "\n")
    
    # Display configuration
    NERConfig.display_config()
    
    # Create directories
    create_directories()
    
    # Log experiment start
    log_experiment("=" * 70)
    log_experiment("NEW EXPERIMENT STARTED")
    log_experiment(f"Train size: {NERConfig.TRAIN_SIZE}")
    log_experiment(f"Models: {list(NERConfig.MODELS.keys())}")
    
    print("\n Initialization complete!")
    


# ============================================================================
# DATA LOADING FUNCTIONS
# ============================================================================

def load_conll2003_data():
    #Load and subset CoNLL-2003 dataset.#
    print("\n Loading CoNLL-2003...")
    dataset = load_dataset(NERConfig.DATASET_NAME)
    
    # ADDED: Remap labels for compatibility
    print(" Remapping dataset labels...")
    dataset = dataset.map(remap_dataset_labels)
    
    train_data = dataset['train']
    val_data = dataset['validation']
    test_data = dataset['test']
    
    if NERConfig.TRAIN_SIZE:
        train_dataset = train_dataset.select(range(NERConfig.TRAIN_SIZE))
    if NERConfig.VALIDATION_SIZE:
        val_dataset = val_dataset.select(range(NERConfig.VALIDATION_SIZE))
    if NERConfig.TEST_SIZE:
        test_dataset = test_dataset.select(range(NERConfig.TEST_SIZE))
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    return train_dataset, val_dataset, test_dataset

def remap_dataset_labels(dataset):
    # ===========================================================================
    # Remap dataset labels to match model's expected label IDs.
    # Required because lhoestq/conll2003 has different label IDs than original, which is not available anymore.
    # ===========================================================================
    def remap_labels(example):
        # Map dataset's ner_tags to our standard label format
        example["labels"] = [
            model_label2id[dataset_id2label[tag]]
        for tag in example["ner_tags"]  
        ]
        return example
    
    return dataset.map(remap_labels)


def explore_dataset(dataset, split_name="train", num_examples=3):
    #
    # Explore and display dataset statistics and examples.
    
    #Args:
    #    dataset: Hugging Face dataset
    #    split_name: Name of the split (for display)
    #    num_examples: Number of examples to display
    #
    print(f"\n{'=' * 70}")
    print(f"EXPLORING {split_name.upper()} DATASET")
    print(f"{'=' * 70}")
    
    # Dataset structure
    print(f"\n Dataset Features:")
    print(f"  {dataset.features}")
    
    # Label distribution
    print(f"\n  Label Distribution Analysis:")
    all_labels = []
    for example in dataset:
        all_labels.extend(example['ner_tags'])
    
    label_counts = {}
    for label_id in all_labels:
        label_name = NERConfig.ID2LABEL[label_id]
        label_counts[label_name] = label_counts.get(label_name, 0) + 1
    
    # Sort by count
    sorted_labels = sorted(label_counts.items(), key=lambda x: x[1], reverse=True)
    
    total_tokens = len(all_labels)
    print(f"\n  Total tokens: {total_tokens:,}")
    print(f"\n  Label breakdown:")
    for label, count in sorted_labels:
        percentage = (count / total_tokens) * 100
        bar = "█" * int(percentage / 2)
        print(f"    {label:8s}: {count:6,} ({percentage:5.2f}%) {bar}")
    
    # Entity type distribution (group B- and I- tags)
    print(f"\n Entity Type Distribution:")
    entity_types = {'PER': 0, 'ORG': 0, 'LOC': 0, 'MISC': 0}
    for label, count in label_counts.items():
        if label.startswith('B-') or label.startswith('I-'):
            entity_type = label.split('-')[1]
            entity_types[entity_type] += count
    
    total_entities = sum(entity_types.values())
    for entity_type, count in sorted(entity_types.items(), key=lambda x: x[1], reverse=True):
        percentage = (count / total_entities) * 100
        print(f"    {entity_type:6s}: {count:6,} ({percentage:5.2f}%)")
    
    # Example sentences
    print(f"\n Sample Examples:")
    for i in range(min(num_examples, len(dataset))):
        example = dataset[i]
        print(f"\n  Example {i+1}:")
        print(f"  Tokens: {' '.join(example['tokens'][:20])}..." if len(example['tokens']) > 20 else f"  Tokens: {' '.join(example['tokens'])}")
        
        # Show entities in this example
        tokens = example['tokens']
        labels = [NERConfig.ID2LABEL[label_id] for label_id in example['ner_tags']]
        
        entities = []
        current_entity = []
        current_label = None
        
        for token, label in zip(tokens, labels):
            if label.startswith('B-'):
                if current_entity:
                    entities.append((current_label, ' '.join(current_entity)))
                current_entity = [token]
                current_label = label[2:]
            elif label.startswith('I-') and current_label:
                current_entity.append(token)
            else:
                if current_entity:
                    entities.append((current_label, ' '.join(current_entity)))
                current_entity = []
                current_label = None
        
        if current_entity:
            entities.append((current_label, ' '.join(current_entity)))
        
        if entities:
            print(f"  Entities:")
            for entity_type, entity_text in entities:
                print(f"    - {entity_type}: '{entity_text}'")
        else:
            print(f"  Entities: None")

def analyze_sequence_lengths(dataset, split_name="train"):
    #
    #Analyze sequence length distribution to inform max_length setting.
    
    #Args:
    #    dataset: Hugging Face dataset
    #    split_name: Name of the split (for display)
    #
    print(f"\n Sequence Length Analysis ({split_name}):")
    
    lengths = [len(example['tokens']) for example in dataset]
    
    print(f"  - Min length: {min(lengths)}")
    print(f"  - Max length: {max(lengths)}")
    print(f"  - Mean length: {np.mean(lengths):.2f}")
    print(f"  - Median length: {np.median(lengths):.0f}")
    print(f"  - 95th percentile: {np.percentile(lengths, 95):.0f}")
    print(f"  - 99th percentile: {np.percentile(lengths, 99):.0f}")
    
    # Check how many sequences exceed max_length
    exceeding = sum(1 for l in lengths if l > NERConfig.MAX_LENGTH)
    print(f"\n    Sequences exceeding max_length ({NERConfig.MAX_LENGTH}): {exceeding} ({(exceeding/len(lengths)*100):.2f}%)")
    
    if exceeding > 0:
        print(f"  !!! These sequences will be truncated during tokenization.")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Load data
    train_dataset, val_dataset, test_dataset = load_conll2003_data()
    
    # Explore training data
    explore_dataset(train_dataset, split_name="train", num_examples=2)
    
    # Analyze sequence lengths
    analyze_sequence_lengths(train_dataset, split_name="train")
    analyze_sequence_lengths(test_dataset, split_name="test")
    
    # Log data loading
    log_experiment(f"Data loaded - Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    
    print(f"\n{'=' * 70}")
    print(" Data loading and exploration complete!")
    print(f"{'=' * 70}")
    

# ============================================================================
# Data Preprocessing & Tokenization (CRITICAL for NER) Section

# This section handles the complex task of aligning labels with subword tokens.

# 1. Subword tokenization (WordPiece/BPE) splits words into multiple tokens
# 2. Labels must be aligned with all subword tokens
# 3. Special tokens ([CLS], [SEP], [PAD]) should not have labels
# 4. We use -100 for ignored tokens (PyTorch convention)
# ===========================================================================

# ============================================================================
# TOKENIZATION & LABEL ALIGNMENT FUNCTIONS
# ============================================================================

def tokenize_and_align_labels(examples, tokenizer):
    # ============================================================================
    #
    # Tokenize text and align NER labels with subword tokens.
    #
    # This is the MOST CRITICAL function in NER preprocessing.
    #
    #Args:
    #    examples: Batch of examples from dataset
    #    tokenizer: Hugging Face tokenizer
    #
    #Returns:
    #    dict: Tokenized inputs with aligned labels
    #
    #Logic:
    #    1. Tokenize words (may split into subwords)
    #    2. For each word's label:
    #       - Assign label to FIRST subword token
    #       - Assign -100 to subsequent subword tokens (ignored in loss)
    #       - Assign -100 to special tokens ([CLS], [SEP], [PAD])
    #
    #Example:
    #    Word: "Washington" -> Subwords: ["Wash", "##ington"]
    #    Label: B-LOC -> Labels: [B-LOC, -100]
    # ============================================================================
    
    # Tokenize all words
    # is_split_into_words=True tells tokenizer input is already split
    # truncation=True ensures we don't exceed max_length
    # padding=False because we'll pad in batches later
    tokenized_inputs = tokenizer(
        examples['tokens'],
        truncation=True,
        is_split_into_words=True,
        max_length=NERConfig.MAX_LENGTH,
        padding=False  # We'll use DataCollator for dynamic padding
    )
    
    labels = []
    
    # Process each example in the batch
    # CHANGED: Use 'labels' instead of 'ner_tags' (after remapping)
    label_field = 'labels' if 'labels' in examples else 'ner_tags'
    for i, label in enumerate(examples[label_field]):
        # word_ids maps each token to its original word index
        # Special tokens get None
        # Example: [None, 0, 1, 1, 2, None] means:
        #   - Token 0: [CLS] (special)
        #   - Token 1: word 0
        #   - Token 2-3: word 1 (subwords)
        #   - Token 4: word 2
        #   - Token 5: [SEP] (special)
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        
        previous_word_idx = None
        label_ids = []
        
        for word_idx in word_ids:
            # Special tokens get -100 (ignored in loss computation)
            if word_idx is None:
                label_ids.append(-100)
            
            # First token of a word gets the actual label
            elif word_idx != previous_word_idx:
                label_ids.append(label[word_idx])
            
            # Subsequent tokens of same word get -100
            # This prevents counting the same entity multiple times
            else:
                label_ids.append(-100)
            
            previous_word_idx = word_idx
        
        labels.append(label_ids)
    
    tokenized_inputs["labels"] = labels
    return tokenized_inputs

def preprocess_data(train_data, val_data, test_data, tokenizer):
    # ============================================================================
    #Preprocess all datasets with the given tokenizer.
    #
    #Args:
    #    train_data: Training dataset
    #    val_data: Validation dataset
    #    test_data: Test dataset
    #    tokenizer: Hugging Face tokenizer
    #
    #Returns:
    #    tuple: (tokenized_train, tokenized_val, tokenized_test)
    # ============================================================================
    print(f"\n🔧 Preprocessing data with {tokenizer.__class__.__name__}...")
    print(f"  - Tokenizer vocab size: {tokenizer.vocab_size:,}")
    print(f"  - Max sequence length: {NERConfig.MAX_LENGTH}")
    
    # Tokenize datasets
    print("\n  Processing train data...")
    tokenized_train = train_data.map(
        lambda x: tokenize_and_align_labels(x, tokenizer),
        batched=True,
        remove_columns=train_data.column_names,
        desc="Tokenizing train"
    )
    
    print("  Processing validation data...")
    tokenized_val = val_data.map(
        lambda x: tokenize_and_align_labels(x, tokenizer),
        batched=True,
        remove_columns=val_data.column_names,
        desc="Tokenizing validation"
    )
    
    print("  Processing test data...")
    tokenized_test = test_data.map(
        lambda x: tokenize_and_align_labels(x, tokenizer),
        batched=True,
        remove_columns=test_data.column_names,
        desc="Tokenizing test"
    )
    
    print(" Preprocessing complete!")
    
    return tokenized_train, tokenized_val, tokenized_test

def verify_tokenization(dataset, tokenizer, num_examples=2):
    # ===========================================================================
    #Verify tokenization is working correctly by showing examples.
    #
    #Args:
    #    dataset: Original dataset
    #    tokenizer: Tokenizer used
    #    num_examples: Number of examples to show
    # ===========================================================================
    print(f"\n{'=' * 70}")
    print(" TOKENIZATION VERIFICATION")
    print(f"{'=' * 70}")
    
    for i in range(min(num_examples, len(dataset))):
        example = dataset[i]
        
        # Tokenize single example
        tokens = example['tokens']
        labels = example['ner_tags']
        
        tokenized = tokenizer(
            tokens,
            is_split_into_words=True,
            truncation=True,
            max_length=NERConfig.MAX_LENGTH
        )
        
        word_ids = tokenized.word_ids()
        
        print(f"\n Example {i+1}:")
        print(f"\n  Original tokens ({len(tokens)}):")
        print(f"    {' '.join(tokens[:15])}..." if len(tokens) > 15 else f"    {' '.join(tokens)}")
        
        print(f"\n  Subword tokens ({len(tokenized['input_ids'])}):")
        subwords = tokenizer.convert_ids_to_tokens(tokenized['input_ids'])
        print(f"    {' '.join(subwords[:20])}..." if len(subwords) > 20 else f"    {' '.join(subwords)}")
        
        # Show label alignment for first few tokens
        print(f"\n  Label alignment (first 10 tokens):")
        print(f"    {'Token':<20} {'WordIdx':<10} {'Label':<10}")
        print(f"    {'-'*40}")
        
        previous_word_idx = None
        for j in range(min(10, len(subwords))):
            token = subwords[j]
            word_idx = word_ids[j]
            
            if word_idx is None:
                label = "-100 (special)"
            elif word_idx != previous_word_idx:
                label = NERConfig.ID2LABEL[labels[word_idx]]
            else:
                label = "-100 (subword)"
            
            print(f"    {token:<20} {str(word_idx):<10} {label:<10}")
            previous_word_idx = word_idx
    
    print(f"\n{'=' * 70}")

# ============================================================================
# DATA COLLATOR
# ============================================================================

def get_data_collator(tokenizer):
    # ===========================================================================
    #Create data collator for dynamic padding.
    #
    #Dynamic padding pads each batch to the length of its longest sequence,
    #rather than padding all sequences to MAX_LENGTH. This saves memory.
    #
    #Args:
    #    tokenizer: Hugging Face tokenizer
    #
    #Returns:
    #    DataCollatorForTokenClassification
    # ===========================================================================
    data_collator = DataCollatorForTokenClassification(
        tokenizer=tokenizer,
        padding=True,  # Pad to longest sequence in batch
        max_length=NERConfig.MAX_LENGTH,
        label_pad_token_id=-100  # Pad labels with -100 (ignored in loss)
    )
    
    return data_collator

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print(f"\n{'_ ' * 35}")
    print("DATA PREPROCESSING")
    print(f"{'_ ' * 35}\n")
    
    # Load a tokenizer for demonstration (we'll load per-model later)
    print(" Loading BERT tokenizer for demonstration...")
    demo_tokenizer = AutoTokenizer.from_pretrained(NERConfig.MODELS['bert'])
    
    # Verify tokenization on original data
    verify_tokenization(train_dataset, demo_tokenizer, num_examples=2)
    
    # Show data collator info
    print("\n Data Collator:")
    data_collator = get_data_collator(demo_tokenizer)
    print(f"  - Type: {data_collator.__class__.__name__}")
    print(f"  - Padding strategy: Dynamic (to longest in batch)")
    print(f"  - Label padding: -100 (ignored in loss)")
    
    print(f"\n{'=' * 70}")
    print(" Preprocessing functions ready!")
    print(f"{'=' * 70}")

# ============================================================================
# Model Training Infrastructure Section
#
# This section sets up the training pipeline that will be reused for all models.
# ============================================================================

# ============================================================================
# MODEL LOADING FUNCTIONS
# ============================================================================

def load_model_and_tokenizer(model_name_or_path, is_pretrained_ner=False):
    """
    Load model and tokenizer for NER task.
    
    Args:
        model_name_or_path: Model identifier or path
        is_pretrained_ner: If True, model is already fine-tuned for NER
    
    Returns:
        tuple: (model, tokenizer)
    """
    print(f"\n Loading model: {model_name_or_path}")
    
    try:
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            add_prefix_space=True if 'roberta' in model_name_or_path.lower() else False
        )
        
        # Load model
        if is_pretrained_ner:
            # Pre-finetuned model already has correct number of labels
            model = AutoModelForTokenClassification.from_pretrained(
                model_name_or_path
            )
            print(f"   Loaded pre-finetuned NER model")
        else:
            # Initialize model with our label configuration
            model = AutoModelForTokenClassification.from_pretrained(
                model_name_or_path,
                num_labels=NERConfig.NUM_LABELS,
                id2label=NERConfig.ID2LABEL,
                label2id=NERConfig.LABEL2ID
            )
            print(f"   Loaded model for fine-tuning")
        
        # Model info
        num_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print(f"  - Total parameters: {num_params:,}")
        print(f"  - Trainable parameters: {trainable_params:,}")
        print(f"  - Model size: ~{num_params * 4 / 1e6:.2f} MB (FP32)")
        
        return model, tokenizer
    
    except Exception as e:
        print(f"  !!!!! Error loading model: {str(e)}")
        raise

# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================

def get_training_args(output_dir, run_name):
    # ==========================================================================
    #
    #Create training arguments for Hugging Face Trainer.
    #
    #Args:
    #    output_dir: Directory to save model checkpoints
    #    run_name: Name for this training run
    #
    #Returns:
    #    TrainingArguments
    # ==========================================================================
    
    training_args = TrainingArguments(
        # Output settings
        output_dir=output_dir,
        overwrite_output_dir=True,
        
        # Training hyperparameters
        num_train_epochs=NERConfig.NUM_EPOCHS,
        per_device_train_batch_size=NERConfig.BATCH_SIZE,
        per_device_eval_batch_size=NERConfig.BATCH_SIZE * 2,  # Can use larger batch for eval
        gradient_accumulation_steps=NERConfig.GRADIENT_ACCUMULATION_STEPS,
        
        # Optimization
        learning_rate=NERConfig.LEARNING_RATE,
        weight_decay=NERConfig.WEIGHT_DECAY,
        warmup_ratio=NERConfig.WARMUP_RATIO,
        
        # Evaluation strategy
        eval_strategy=NERConfig.EVAL_STRATEGY,
        save_strategy=NERConfig.SAVE_STRATEGY,
        save_total_limit=2,  # Keep only 2 best checkpoints
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        
        # Logging
        logging_dir=f"{NERConfig.LOGS_DIR}/{run_name}",
        logging_steps=NERConfig.LOGGING_STEPS,
        logging_first_step=True,
        report_to="none",  # Disable wandb/tensorboard for simplicity
        
        # Performance
        fp16=NERConfig.FP16,
        dataloader_num_workers=0,  # Set to 0 to avoid multiprocessing issues
        
        # Reproducibility
        seed=42,
        
        # Other
        run_name=run_name,
        disable_tqdm=False,
        remove_unused_columns=True,
    )
    
    return training_args

# ============================================================================
# CUSTOM TRAINER WITH METRICS
# ============================================================================

class NERTrainer(Trainer):
    # ===========================================================================
    #Custom Trainer that computes NER metrics during training.
    # ===========================================================================
    
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        # =========================================================================
        #Compute loss, handling -100 labels correctly.
        #
        #PyTorch CrossEntropyLoss ignores -100 by default.
        # =========================================================================
        labels = inputs.get("labels")
        outputs = model(**inputs)
        loss = outputs.loss
        
        return (loss, outputs) if return_outputs else loss

def compute_metrics(p):
    #   ========================================================================
    #Compute evaluation metrics for NER.
    #
    #Uses seqeval library which properly handles IOB2 format.
    #
    #Args:
    #    p: Predictions object with predictions and label_ids
    #
    #Returns:
    #    dict: Metrics (precision, recall, f1)
    #  ========================================================================
    predictions, labels = p
    
    # Get predictions (argmax of logits)
    predictions = np.argmax(predictions, axis=2)
    
    # Remove ignored index (special tokens) and convert to labels
    true_predictions = []
    true_labels = []
    
    for prediction, label in zip(predictions, labels):
        true_pred = []
        true_label = []
        
        for pred_id, label_id in zip(prediction, label):
            if label_id != -100:  # Ignore special tokens
                true_pred.append(NERConfig.ID2LABEL[pred_id])
                true_label.append(NERConfig.ID2LABEL[label_id])
        
        true_predictions.append(true_pred)
        true_labels.append(true_label)
    
    # Compute metrics using seqeval
    # seqeval properly handles entity-level metrics for IOB2 format
    precision = precision_score(true_labels, true_predictions)
    recall = recall_score(true_labels, true_predictions)
    f1 = f1_score(true_labels, true_predictions)
    
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

# ============================================================================
# TRAINING FUNCTION
# ============================================================================

def train_model(
    model_name: str,
    model_path: str,
    train_dataset,
    val_dataset,
    tokenized_train,
    tokenized_val
):
    # ===========================================================================
    #Train a single model.
    #
    #Args:
    #    model_name: Short name (e.g., 'bert', 'distilbert')
    #    model_path: Full model path or identifier
    #    train_dataset: Original training dataset (for logging)
    #    val_dataset: Original validation dataset (for logging)
    #    tokenized_train: Tokenized training data
    #    tokenized_val: Tokenized validation data
    #
    #Returns:
    #    dict: Training results and metrics
    # ===========================================================================
    print(f"\n{'=' * 70}")
    print(f" TRAINING MODEL: {model_name.upper()}")
    print(f"{'=' * 70}")
    
    start_time = time.time()
    
    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(model_path, is_pretrained_ner=False)
    model.to(NERConfig.DEVICE)
    
    # Get data collator
    data_collator = get_data_collator(tokenizer)
    
    # Training arguments
    output_dir = os.path.join(NERConfig.OUTPUT_DIR, model_name)
    training_args = get_training_args(output_dir, run_name=model_name)
    
    print(f"\n  Training Configuration:")
    print(f"  - Effective batch size: {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")
    print(f"  - Learning rate: {training_args.learning_rate}")
    print(f"  - Epochs: {training_args.num_train_epochs}")
    print(f"  - Warmup ratio: {training_args.warmup_ratio}")
    print(f"  - Weight decay: {training_args.weight_decay}")
    print(f"  - FP16: {training_args.fp16}")
    
    # Calculate total training steps
    num_update_steps_per_epoch = len(tokenized_train) // (
        training_args.per_device_train_batch_size * 
        training_args.gradient_accumulation_steps
    )
    total_steps = num_update_steps_per_epoch * training_args.num_train_epochs
    warmup_steps = int(total_steps * training_args.warmup_ratio)
    
    print(f"  - Total training steps: {total_steps}")
    print(f"  - Warmup steps: {warmup_steps}")
    
    # Initialize trainer
    trainer = NERTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    
    # Train
    print(f"\n  Starting training...")
    log_experiment(f"Training {model_name} started")
    
    try:
        train_result = trainer.train()
        
        training_time = time.time() - start_time
        
        print(f"\n Training completed!")
        print(f"  - Training time: {training_time:.2f}s ({training_time/60:.2f} min)")
        print(f"  - Final train loss: {train_result.training_loss:.4f}")
        
        # Save model
        trainer.save_model(output_dir)
        tokenizer.save_pretrained(output_dir)
        print(f"  - Model saved to: {output_dir}")
        
        # Get final metrics on validation set
        print(f"\n Final validation metrics:")
        eval_results = trainer.evaluate()
        
        for key, value in eval_results.items():
            print(f"  - {key}: {value:.4f}")
        
        # Log results
        log_experiment(f"Training {model_name} completed - F1: {eval_results['eval_f1']:.4f}, Time: {training_time:.2f}s")
        
        # Prepare results dictionary
        results = {
            'model_name': model_name,
            'model_path': model_path,
            'training_time': training_time,
            'train_loss': train_result.training_loss,
            'eval_precision': eval_results['eval_precision'],
            'eval_recall': eval_results['eval_recall'],
            'eval_f1': eval_results['eval_f1'],
            'num_params': sum(p.numel() for p in model.parameters()),
        }
        
        return results
    
    except Exception as e:
        print(f"\n !!!!! Error during training: {str(e)}")
        log_experiment(f"Training {model_name} failed: {str(e)}")
        raise

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print(f"\n{'_ ' * 35}")
    print("TRAINING INFRASTRUCTURE READY")
    print(f"{'_ ' * 35}\n")
    
    print(" All training functions defined:")
    print("  - load_model_and_tokenizer()")
    print("  - get_training_args()")
    print("  - NERTrainer (custom trainer)")
    print("  - compute_metrics()")
    print("  - train_model()")



# ============================================================================
# BATCH TRAINING FUNCTION - Train all models and collect results.
# ============================================================================

def train_all_models(train_dataset, val_dataset, test_dataset):
    # ===========================================================================
    #Train all models specified in config and collect results.
    #
    #Args:
    #    train_dataset: Original training dataset
    #    val_dataset: Original validation dataset
    #    test_dataset: Original test dataset
    #
    #Returns:
    #    dict: Results for all models
    # ===========================================================================
    all_results = {}
    
    print(f"\n{'_ ' * 35}")
    print("TRAINING ALL MODELS")
    print(f"{'_ ' * 35}\n")
    
    print(f"Models to train: {list(NERConfig.MODELS.keys())}")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Train each model
    for model_name, model_path in NERConfig.MODELS.items():
        print(f"\n{'─' * 70}")
        print(f"Model {list(all_results.keys()).__len__() + 1}/{len(NERConfig.MODELS)}: {model_name}")
        print(f"{'─' * 70}")
        
        try:
            # Load tokenizer for this model
            tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                add_prefix_space=True if 'roberta' in model_path.lower() else False
            )
            
            # Preprocess data with this tokenizer
            print(f"\n Preprocessing data with {model_name} tokenizer...")
            tokenized_train, tokenized_val, tokenized_test = preprocess_data(
                train_dataset, val_dataset, test_dataset, tokenizer
            )
            
            # Train model
            results = train_model(
                model_name=model_name,
                model_path=model_path,
                train_dataset=train_dataset,
                val_dataset=val_dataset,
                tokenized_train=tokenized_train,
                tokenized_val=tokenized_val
            )
            
            # Store results
            all_results[model_name] = results
            
            # Save tokenized test data for later evaluation
            all_results[model_name]['tokenized_test'] = tokenized_test
            all_results[model_name]['tokenizer'] = tokenizer
            
            print(f"\n {model_name} training complete!")
            
        except Exception as e:
            print(f"\n !!!!! Failed to train {model_name}: {str(e)}")
            log_experiment(f"Failed to train {model_name}: {str(e)}")
            continue
    
    print(f"\n{'=' * 70}")
    print(f" ALL MODELS TRAINED: {len(all_results)}/{len(NERConfig.MODELS)} successful")
    print(f"{'=' * 70}")
    
    return all_results

def display_training_summary(all_results):
    # ===========================================================================
    #Display summary table of training results.
    #
    #Args:
    #    all_results: Dictionary of results from all models
    # ===========================================================================
    print(f"\n{'_ ' * 35}")
    print("TRAINING SUMMARY")
    print(f"{'_ ' * 35}\n")
    
    if not all_results:
        print("!!!!! No models were successfully trained.")
        return
    
    # Create summary table
    print(f"{'Model':<15} {'Params':<12} {'Time (min)':<12} {'Val F1':<10} {'Val Prec':<10} {'Val Rec':<10}")
    print(f"{'─'*75}")
    
    for model_name, results in all_results.items():
        params_m = results['num_params'] / 1e6
        time_min = results['training_time'] / 60
        f1 = results['eval_f1']
        prec = results['eval_precision']
        rec = results['eval_recall']
        
        print(f"{model_name:<15} {params_m:>6.1f}M     {time_min:>6.2f}      {f1:>6.4f}    {prec:>6.4f}    {rec:>6.4f}")
    
    print(f"{'─'*75}")
    
    # Find best model
    best_model = max(all_results.items(), key=lambda x: x[1]['eval_f1'])
    print(f"\n Best Model (by Val F1): {best_model[0].upper()} (F1: {best_model[1]['eval_f1']:.4f})")
    
    # Speed comparison
    fastest_model = min(all_results.items(), key=lambda x: x[1]['training_time'])
    print(f" Fastest Training: {fastest_model[0].upper()} ({fastest_model[1]['training_time']/60:.2f} min)")
    
    # Size comparison
    smallest_model = min(all_results.items(), key=lambda x: x[1]['num_params'])
    print(f" Smallest Model: {smallest_model[0].upper()} ({smallest_model[1]['num_params']/1e6:.1f}M params)")

# ============================================================================
# SAVE RESULTS
# ============================================================================

def save_results(all_results, filename='training_results.json'):
    """
    Save training results to JSON file.
    
    Args:
        all_results: Dictionary of results
        filename: Output filename
    """
    output_path = os.path.join(NERConfig.RESULTS_DIR, filename)
    
    # Prepare results for JSON (remove non-serializable objects)
    json_results = {}
    for model_name, results in all_results.items():
        json_results[model_name] = {
            'model_name': results['model_name'],
            'model_path': results['model_path'],
            'training_time': results['training_time'],
            'train_loss': results['train_loss'],
            'eval_precision': results['eval_precision'],
            'eval_recall': results['eval_recall'],
            'eval_f1': results['eval_f1'],
            'num_params': results['num_params'],
        }
    
    with open(output_path, 'w') as f:
        json.dump(json_results, f, indent=2)
    
    print(f"\n Results saved to: {output_path}")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print(f"\n{'_ ' * 35}")
    print("STARTING TRAINING PIPELINE")
    print(f"{'_ ' * 35}\n")
    
    # Train all models
    training_results = train_all_models(train_dataset, val_dataset, test_dataset)
    
    # Display summary
    display_training_summary(training_results)
    
    # Save results
    save_results(training_results)
    
    # Log completion
    log_experiment("=" * 70)
    log_experiment(f"Training completed for {len(training_results)} models")
    log_experiment("=" * 70)
    
    print(f"\n{'=' * 70}")
    print(" Training phase complete!")
    print(f"{'=' * 70}")
    


# ============================================================================
# EVALUATION FUNCTIONS - Comprehensive Evaluation & Baseline Comparison
# ============================================================================
# Evaluate all trained models + pre-finetuned baseline on test set.
# Report detailed metrics including per-entity-type performance.
# ===========================================================================

def evaluate_model_on_test(model_path, tokenized_test, model_name="model"):
    # ===========================================================================
    #Evaluate a model on test set with detailed metrics.
    #
    #Args:
    #    model_path: Path to saved model or model identifier
    #    tokenized_test: Tokenized test dataset
    #    model_name: Name for display
    #
    #Returns:
    #    dict: Detailed evaluation metrics
    # ===========================================================================
    print(f"\n{'─' * 70}")
    print(f" Evaluating: {model_name.upper()}")
    print(f"{'─' * 70}")
    
    try:
        # Load model and tokenizer
        model = AutoModelForTokenClassification.from_pretrained(model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model.to(NERConfig.DEVICE)
        model.eval()
        
        # Create data collator
        data_collator = get_data_collator(tokenizer)
        
        # Create trainer for evaluation
        training_args = TrainingArguments(
            output_dir=os.path.join(NERConfig.OUTPUT_DIR, f"{model_name}_eval"),
            per_device_eval_batch_size=NERConfig.BATCH_SIZE * 2,
            report_to="none",
        )
        
        trainer = Trainer(
            model=model,
            args=training_args,
            data_collator=data_collator,
            tokenizer=tokenizer,
            compute_metrics=compute_metrics,
        )
        
        # Evaluate
        print(f"  Running evaluation on {len(tokenized_test)} test samples...")
        eval_start = time.time()
        predictions_output = trainer.predict(tokenized_test)
        eval_time = time.time() - eval_start
        
        # Extract predictions and labels
        predictions = np.argmax(predictions_output.predictions, axis=2)
        labels = predictions_output.label_ids
        
        # Convert to label strings (excluding -100)
        true_predictions = []
        true_labels = []
        
        for prediction, label in zip(predictions, labels):
            true_pred = []
            true_label = []
            
            for pred_id, label_id in zip(prediction, label):
                if label_id != -100:
                    true_pred.append(NERConfig.ID2LABEL[pred_id])
                    true_label.append(NERConfig.ID2LABEL[label_id])
            
            true_predictions.append(true_pred)
            true_labels.append(true_label)
        
        # Overall metrics
        overall_precision = precision_score(true_labels, true_predictions)
        overall_recall = recall_score(true_labels, true_predictions)
        overall_f1 = f1_score(true_labels, true_predictions)
        
        print(f"\n   Evaluation complete! (Time: {eval_time:.2f}s)")
        print(f"\n  Overall Metrics:")
        print(f"    Precision: {overall_precision:.4f}")
        print(f"    Recall:    {overall_recall:.4f}")
        print(f"    F1-Score:  {overall_f1:.4f}")
        
        # Per-entity-type metrics using classification_report
        print(f"\n  Per-Entity-Type Metrics:")
        report = classification_report(true_labels, true_predictions, digits=4, output_dict=True)
        
        # Display entity-specific metrics
        entity_types = ['PER', 'ORG', 'LOC', 'MISC']
        print(f"\n    {'Entity':<8} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}")
        print(f"    {'─'*55}")
        
        for entity_type in entity_types:
            if entity_type in report:
                prec = report[entity_type]['precision']
                rec = report[entity_type]['recall']
                f1 = report[entity_type]['f1-score']
                support = report[entity_type]['support']
                print(f"    {entity_type:<8} {prec:<12.4f} {rec:<12.4f} {f1:<12.4f} {support:<10.0f}")
        
        # Micro/Macro averages
        print(f"\n    {'Metric':<8} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
        print(f"    {'─'*45}")
        
        if 'micro avg' in report:
            micro = report['micro avg']
            print(f"    {'Micro':<8} {micro['precision']:<12.4f} {micro['recall']:<12.4f} {micro['f1-score']:<12.4f}")
        
        if 'macro avg' in report:
            macro = report['macro avg']
            print(f"    {'Macro':<8} {macro['precision']:<12.4f} {macro['recall']:<12.4f} {macro['f1-score']:<12.4f}")
        
        # Prepare results dictionary
        results = {
            'model_name': model_name,
            'overall_precision': overall_precision,
            'overall_recall': overall_recall,
            'overall_f1': overall_f1,
            'eval_time': eval_time,
            'per_entity_metrics': {
                entity_type: {
                    'precision': report.get(entity_type, {}).get('precision', 0),
                    'recall': report.get(entity_type, {}).get('recall', 0),
                    'f1': report.get(entity_type, {}).get('f1-score', 0),
                    'support': report.get(entity_type, {}).get('support', 0),
                }
                for entity_type in entity_types if entity_type in report
            },
            'full_report': report
        }
        
        return results
    
    except Exception as e:
        print(f"  !!!!! Error during evaluation: {str(e)}")
        raise

def evaluate_baseline_model(test_dataset):
    # ==========================================================================
    #Evaluate the pre-finetuned baseline model.
    #
    #Args:
    #    test_dataset: Original test dataset
    #
    #Returns:
    #    dict: Evaluation results
    # ==========================================================================
    print(f"\n{'_ ' * 35}")
    print("EVALUATING BASELINE MODEL")
    print(f"{'_ ' * 35}\n")
    
    print(f"Baseline model: {NERConfig.BASELINE_MODEL}")
    
    # Load baseline tokenizer and preprocess test data
    baseline_model = AutoModelForTokenClassification.from_pretrained(NERConfig.BASELINE_MODEL)
    baseline_tokenizer = AutoTokenizer.from_pretrained(NERConfig.BASELINE_MODEL)
    baseline_config = AutoConfig.from_pretrained(NERConfig.BASELINE_MODEL)
    
    # ADDED: Get model's label mapping
    model_label2id = {v: k for k, v in baseline_config.id2label.items()}
    
    # ADDED: Remap dataset labels to model's expected IDs
    def remap_for_baseline(example):
        example["labels"] = [
            model_label2id[NERConfig.DATASET_ID2LABEL[tag]]
            for tag in example["ner_tags"]
        ]
        return example
    
    # Apply remapping
    remapped_test = test_dataset.map(remap_for_baseline)

def evaluate_all_trained_models(training_results, test_dataset):
    # ==========================================================================
    #Evaluate all trained models on test set.
    #
    #Args:
    #    training_results: Results from training phase
    #    test_dataset: Original test dataset
    #
    #Returns:
    #    dict: Evaluation results for all models
    # ==========================================================================
    print(f"\n{'_ ' * 35}")
    print("EVALUATING ALL TRAINED MODELS ON TEST SET")
    print(f"{'_ ' * 35}\n")
    
    eval_results = {}
    
    for model_name, train_result in training_results.items():
        model_path = os.path.join(NERConfig.OUTPUT_DIR, model_name)
        tokenized_test = train_result['tokenized_test']
        
        try:
            results = evaluate_model_on_test(
                model_path,
                tokenized_test,
                model_name=model_name
            )
            eval_results[model_name] = results
            
        except Exception as e:
            print(f"\n !!!!!% Failed to evaluate {model_name}: {str(e)}")
            continue
    
    return eval_results

# ============================================================================
# COMPARISON & VISUALIZATION
# ============================================================================

def create_comparison_table(eval_results, baseline_results):
    # ==========================================================================
    #Create comprehensive comparison table.
    #
    #Args:
    #    eval_results: Results for trained models
    #    baseline_results: Results for baseline model
    # ==========================================================================
    print(f"\n{'_ ' * 35}")
    print("MODEL COMPARISON: TEST SET RESULTS")
    print(f"{'_ ' * 35}\n")
    
    # Combine all results
    all_results = {**eval_results, 'baseline': baseline_results}
    
    # Overall metrics comparison
    print(f"{'Model':<20} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Eval Time (s)':<15}")
    print(f"{'─'*71}")
    
    for model_name, results in all_results.items():
        prec = results['overall_precision']
        rec = results['overall_recall']
        f1 = results['overall_f1']
        time_s = results['eval_time']
        
        marker = "= " if model_name == 'baseline' else "   "
        print(f"{marker}{model_name:<17} {prec:<12.4f} {rec:<12.4f} {f1:<12.4f} {time_s:<15.2f}")
    
    print(f"{'─'*71}")
    
    # Find best trained model
    best_trained = max(
        [(k, v) for k, v in eval_results.items()],
        key=lambda x: x[1]['overall_f1']
    )
    
    print(f"\n Analysis:")
    print(f"  - Best trained model: {best_trained[0].upper()} (F1: {best_trained[1]['overall_f1']:.4f})")
    print(f"  - Baseline F1: {baseline_results['overall_f1']:.4f}")
    print(f"  - Gap to baseline: {(baseline_results['overall_f1'] - best_trained[1]['overall_f1']):.4f}")
    
    if best_trained[1]['overall_f1'] >= baseline_results['overall_f1']:
        print(f"   Our best model MATCHES or EXCEEDS baseline!")
    else:
        gap_pct = ((baseline_results['overall_f1'] - best_trained[1]['overall_f1']) / baseline_results['overall_f1']) * 100
        print(f"   Our best model is {gap_pct:.2f}% below baseline (expected with smaller training set)")
    
    # Per-entity comparison
    print(f"\n Per-Entity-Type F1 Comparison:")
    entity_types = ['PER', 'ORG', 'LOC', 'MISC']
    
    print(f"\n{'Entity':<8}", end="")
    for model_name in all_results.keys():
        print(f" {model_name:<12}", end="")
    print()
    print(f"{'─'*(8 + 12 * len(all_results))}")
    
    for entity_type in entity_types:
        print(f"{entity_type:<8}", end="")
        for model_name, results in all_results.items():
            f1 = results['per_entity_metrics'].get(entity_type, {}).get('f1', 0)
            print(f" {f1:<12.4f}", end="")
        print()

def visualize_results(eval_results, baseline_results):
    # ==========================================================================
    # Create visualizations of results.
    #
    #Args:
    #    eval_results: Results for trained models
    #    baseline_results: Results for baseline model
    # ==========================================================================
    print(f"\n Creating visualizations...")
    
    all_results = {**eval_results, 'baseline': baseline_results}
    
    # Set up the plot
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Overall metrics comparison
    models = list(all_results.keys())
    precision = [all_results[m]['overall_precision'] for m in models]
    recall = [all_results[m]['overall_recall'] for m in models]
    f1 = [all_results[m]['overall_f1'] for m in models]
    
    x = np.arange(len(models))
    width = 0.25
    
    axes[0].bar(x - width, precision, width, label='Precision', alpha=0.8)
    axes[0].bar(x, recall, width, label='Recall', alpha=0.8)
    axes[0].bar(x + width, f1, width, label='F1-Score', alpha=0.8)
    
    axes[0].set_xlabel('Model')
    axes[0].set_ylabel('Score')
    axes[0].set_title('Overall Model Performance Comparison')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=45, ha='right')
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)
    axes[0].set_ylim([0, 1])
    
    # Plot 2: Per-entity F1 scores
    entity_types = ['PER', 'ORG', 'LOC', 'MISC']
    x_entities = np.arange(len(entity_types))
    width_entity = 0.8 / len(all_results)
    
    for i, (model_name, results) in enumerate(all_results.items()):
        f1_scores = [
            results['per_entity_metrics'].get(et, {}).get('f1', 0)
            for et in entity_types
        ]
        offset = (i - len(all_results)/2) * width_entity + width_entity/2
        axes[1].bar(x_entities + offset, f1_scores, width_entity, label=model_name, alpha=0.8)
    
    axes[1].set_xlabel('Entity Type')
    axes[1].set_ylabel('F1-Score')
    axes[1].set_title('F1-Score by Entity Type')
    axes[1].set_xticks(x_entities)
    axes[1].set_xticklabels(entity_types)
    axes[1].legend()
    axes[1].grid(axis='y', alpha=0.3)
    axes[1].set_ylim([0, 1])
    
    plt.tight_layout()
    
    # Save figure
    plot_path = os.path.join(NERConfig.RESULTS_DIR, 'model_comparison.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"  ✅ Visualization saved to: {plot_path}")
    
    plt.show()

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print(f"\n{'_ ' * 35}")
    print("COMPREHENSIVE EVALUATION PHASE")
    print(f"{'_ ' * 35}\n")
    
    # Evaluate all trained models
    eval_results = evaluate_all_trained_models(training_results, test_dataset)
    
    # Evaluate baseline
    baseline_results = evaluate_baseline_model(test_dataset)
    
    # Create comparison table
    create_comparison_table(eval_results, baseline_results)
    
    # Visualize results
    visualize_results(eval_results, baseline_results)
    
    # Save all results
    all_eval_results = {**eval_results, 'baseline': baseline_results}
    
    # Prepare for JSON (remove non-serializable parts)
    json_results = {}
    for model_name, results in all_eval_results.items():
        json_results[model_name] = {
            'overall_precision': results['overall_precision'],
            'overall_recall': results['overall_recall'],
            'overall_f1': results['overall_f1'],
            'eval_time': results['eval_time'],
            'per_entity_metrics': results['per_entity_metrics'],
        }
    
    output_path = os.path.join(NERConfig.RESULTS_DIR, 'evaluation_results.json')
    with open(output_path, 'w') as f:
        json.dump(json_results, f, indent=2)
    print(f"\n💾 Evaluation results saved to: {output_path}")
    
    # Log completion
    log_experiment("Evaluation completed for all models")
    
    print(f"\n{'=' * 70}")
    print(" Evaluation phase complete!")
    print(f"{'=' * 70}")
    
# ============================================================================
# INFERENCE FUNCTIONS - Inference Demo on Custom Sentences
# ============================================================================
# Demonstrate practical usage of trained models on new text.
# ===========================================================================

def predict_entities(text, model_path, model_name="model"):
    # ==========================================================================
    #Predict named entities in a text string.
    #
    #Args:
    #    text: Input text string
    #    model_path: Path to trained model
    #    model_name: Name for display
    #
    #Returns:
    #    list: List of (entity_text, entity_type, start, end) tuples
    # ==========================================================================

    # Load model and tokenizer
    model = AutoModelForTokenClassification.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model.to(NERConfig.DEVICE)
    model.eval()
    
    # Tokenize input
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=NERConfig.MAX_LENGTH,
        return_offsets_mapping=True
    )
    
    offset_mapping = inputs.pop("offset_mapping")[0]
    inputs = {k: v.to(NERConfig.DEVICE) for k, v in inputs.items()}
    
    # Get predictions
    with torch.no_grad():
        outputs = model(**inputs)
        predictions = torch.argmax(outputs.logits, dim=2)[0]
    
    # Convert to labels
    predicted_labels = [NERConfig.ID2LABEL[pred.item()] for pred in predictions]
    
    # Extract entities with their positions
    entities = []
    current_entity = None
    current_entity_tokens = []
    current_entity_start = None
    
    for i, (label, offset) in enumerate(zip(predicted_labels, offset_mapping)):
        # Skip special tokens
        if offset[0] == 0 and offset[1] == 0:
            continue
        
        if label.startswith('B-'):
            # Save previous entity if exists
            if current_entity:
                entity_text = text[current_entity_start:offset[0]].strip()
                entities.append({
                    'text': entity_text,
                    'type': current_entity,
                    'start': current_entity_start,
                    'end': offset[0]
                })
            
            # Start new entity
            current_entity = label[2:]
            current_entity_start = offset[0]
            current_entity_tokens = [i]
        
        elif label.startswith('I-') and current_entity:
            # Continue current entity
            current_entity_tokens.append(i)
        
        else:  # 'O' label
            # Save previous entity if exists
            if current_entity:
                entity_text = text[current_entity_start:offset[0]].strip()
                entities.append({
                    'text': entity_text,
                    'type': current_entity,
                    'start': current_entity_start,
                    'end': offset[0]
                })
                current_entity = None
                current_entity_tokens = []
                current_entity_start = None
    
    # Save last entity if exists
    if current_entity:
        entity_text = text[current_entity_start:].strip()
        entities.append({
            'text': entity_text,
            'type': current_entity,
            'start': current_entity_start,
            'end': len(text)
        })
    
    return entities

def highlight_entities(text, entities):
    # ==========================================================================
    #Create highlighted version of text with entity annotations.
    #
    #Args:
    #    text: Original text
    #    entities: List of entity dictionaries
    #
    #Returns:
    #   str: Formatted text with highlights
    # ==========================================================================
    if not entities:
        return text
    
    # Sort entities by start position (reverse for replacement)
    sorted_entities = sorted(entities, key=lambda x: x['start'], reverse=True)
    
    # Color codes for entity types
    colors = {
        'PER': '\033[94m',    # Blue
        'ORG': '\033[92m',    # Green
        'LOC': '\033[93m',    # Yellow
        'MISC': '\033[95m',   # Magenta
    }
    reset = '\033[0m'
    
    highlighted_text = text
    for entity in sorted_entities:
        color = colors.get(entity['type'], reset)
        replacement = f"{color}[{entity['text']}]({entity['type']}){reset}"
        highlighted_text = (
            highlighted_text[:entity['start']] +
            replacement +
            highlighted_text[entity['end']:]
        )
    
    return highlighted_text

def demo_inference_on_sentences(model_paths, test_sentences):
    # =========================================================================   
    #Run inference demo on custom sentences for all models.
    #
    #Args:
    #    model_paths: Dictionary of model names to paths
    #    test_sentences: List of test sentences
    # ==========================================================================
    print(f"\n{'_ ' * 35}")
    print("INFERENCE DEMO ON CUSTOM SENTENCES")
    print(f"{'_ ' * 35}\n")
    
    for i, sentence in enumerate(test_sentences, 1):
        print(f"\n{'═' * 70}")
        print(f"Test Sentence {i}:")
        print(f"{'═' * 70}")
        print(f"\n\"{sentence}\"\n")
        print(f"{'─' * 70}")
        
        for model_name, model_path in model_paths.items():
            print(f"\n🤖 {model_name.upper()}:")
            
            try:
                entities = predict_entities(sentence, model_path, model_name)
                
                if entities:
                    print(f"  Found {len(entities)} entities:")
                    for entity in entities:
                        print(f"    - {entity['type']}: '{entity['text']}'")
                    
                    # Show highlighted text
                    highlighted = highlight_entities(sentence, entities)
                    print(f"\n  Highlighted: {highlighted}")
                else:
                    print(f"  No entities found.")
            
            except Exception as e:
                print(f"  !!!!! Error: {str(e)}")
        
        print(f"\n{'─' * 70}")

# ============================================================================
# EXAMPLE TEST SENTENCES
# ============================================================================

# Diverse test sentences covering different entity types and scenarios
TEST_SENTENCES = [
    # Tech industry
    "Apple CEO Tim Cook announced the new iPhone at the Steve Jobs Theater in Cupertino.",
    
    # Politics & Geography
    "President Joe Biden met with Chancellor Olaf Scholz in Berlin to discuss NATO expansion.",
    
    # Business & Finance
    "Amazon and Microsoft are competing for cloud contracts with the European Union.",
    
    # Sports
    "Lionel Messi joined Inter Miami after leaving Paris Saint-Germain last summer.",
    
    # Science & Academia
    "Researchers at MIT and Stanford published groundbreaking findings in Nature magazine.",
    
    # Entertainment
    "Netflix released the new season of Stranger Things, produced by the Duffer Brothers.",
    
    # Mixed entities
    "The World Health Organization warned that COVID-19 variants could emerge in Asia and Africa.",
    
    # Complex sentence
    "During the G20 summit in Rome, Prime Minister Narendra Modi discussed climate policy with the United Nations Secretary-General.",
]

# ============================================================================
# INTERACTIVE INFERENCE (OPTIONAL)
# ============================================================================

def interactive_inference(model_path, model_name="model"):
    # ==========================================================================
    #Interactive mode: user inputs text and gets predictions.
    #
    #Args:
    #    model_path: Path to trained model
    #    model_name: Model name for display
    # ==========================================================================
    print(f"\n{'_ ' * 35}")
    print(f"INTERACTIVE INFERENCE MODE - {model_name.upper()}")
    print(f"{'_ ' * 35}\n")
    print("Enter text to analyze (or 'quit' to exit):\n")
    
    while True:
        try:
            text = input(">>> ")
            
            if text.lower() in ['quit', 'exit', 'q']:
                print("\n Exiting interactive mode.")
                break
            
            if not text.strip():
                continue
            
            entities = predict_entities(text, model_path, model_name)
            
            if entities:
                print(f"\n Found {len(entities)} entities:")
                for entity in entities:
                    print(f"  - {entity['type']}: '{entity['text']}'")
                
                highlighted = highlight_entities(text, entities)
                print(f"\n{highlighted}\n")
            else:
                print("\n !!!! No entities found.\n")
        
        except KeyboardInterrupt:
            print("\n\n Exiting interactive mode.")
            break
        except Exception as e:
            print(f"\n !!!!! Error: {str(e)}\n")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print(f"\n{'_ ' * 35}")
    print("STARTING INFERENCE DEMO")
    print(f"{'_ ' * 35}\n")
    
    # Prepare model paths (all trained models + baseline)
    model_paths = {}
    
    # Add trained models
    for model_name in eval_results.keys():
        model_paths[model_name] = os.path.join(NERConfig.OUTPUT_DIR, model_name)
    
    # Add baseline
    model_paths['baseline'] = NERConfig.BASELINE_MODEL
    
    print(f"Models available for inference: {list(model_paths.keys())}")
    
    # Run demo on test sentences
    demo_inference_on_sentences(model_paths, TEST_SENTENCES)
    
    # Log completion
    log_experiment("Inference demo completed")
    
    print(f"\n{'=' * 70}")
    print(" Inference demo complete!")
    print(f"{'=' * 70}")
    
    # Optional: Interactive mode
    print(f"\n💡 Optional: Run interactive mode with best model?")
    print(f"   Example: interactive_inference(model_paths['bert'], 'bert')")
    
    print(f"\n{'_ ' * 35}")
    print("PIPELINE EXECUTION COMPLETE!")
    print(f"{'_ ' * 35}\n")
    
    print(" Summary of outputs:")
    print(f"  - Trained models: {NERConfig.OUTPUT_DIR}")
    print(f"  - Results & metrics: {NERConfig.RESULTS_DIR}")
    print(f"  - Logs: {NERConfig.LOGS_DIR}")
    print(f"  - Visualization: {os.path.join(NERConfig.RESULTS_DIR, 'model_comparison.png')}")
    
    print(f"\n{'=' * 70}")
    print("Thank you for using the NER Fine-tuning Pipeline!")
    print(f"{'=' * 70}\n")
