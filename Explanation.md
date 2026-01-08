# Technical Approach & Explanation

##  Overview

This document explains the key technical decisions and approach used in the NER fine-tuning pipeline.

  

## 1. Dataset Choice: CoNLL-2003

### Why CoNLL-2003?

 **Standard Benchmark**: Industry-standard dataset for NER evaluation, as far as I understood.  
 **Well-Annotated**: High-quality IOB2 annotations, which is good, especially for learning purposes.  
 **Available on Hugging Face**: Easy to load via `datasets` library, no download, locals space, or slow API needed.  
 **Appropriate Size**: ~14k training samples - enough to learn, not too large to handle, or cause OOM. 
 **Multiple Entity Types**: PER, ORG, LOC, MISC - tests model's versatility  

### IOB2 Tagging Scheme

CoNLL-2003 uses IOB2 format:
- **B-X**: Beginning of entity type X
- **I-X**: Inside entity type X (continuation)
- **O**: Outside any entity

Example:
  
Tokens:  Apple  CEO   Tim    Cook   visited  Paris
Labels:  B-ORG  O     B-PER  I-PER  O        B-LOC
  

This scheme handles:
- Multi-word entities ("Tim Cook")
- Adjacent entities of same type
- Nested structures

  

## 2. Model Selection Strategy

### Models Chosen

#### **1. BERT-base-cased** (Primary Baseline)
- **Pros**: 
  - Well-established performance on NER
  - Good balance of size (110M params) vs performance
  - Case-sensitive (which is important for NER)
- **Cons**: 
  - Slower than DistilBERT in terms of execution
  - Larger memory footprint, can cause OOM
- **Use Case**: Standard choice for production NER

#### **2. DistilBERT-base-cased** (Speed Optimized)
- **Pros**:
  - 40% smaller, 60% faster than BERT
  - Retains ~97% of BERT's performance
  - Lower compute requirements, better memory management
- **Cons**:
  - Slightly lower accuracy than BERT ( but for the purpose it is still considered good)
- **Use Case**: Resource-constrained environments, real-time applications

#### **3. RoBERTa-base** (Performance Optimized)
- **Pros**:
  - Often outperforms BERT on NER
  - Better pretraining (more data, no NSP)
  - Strong on downstream tasks
- **Cons**:
  - Slower training
  - Larger model (125M params)
- **Use Case**: When accuracy is KEY!!

#### **4. Pre-finetuned Baseline** (dbmdz/bert-large-cased-finetuned-conll03-english)
- **Purpose**: Establish upper bound performance
- **Why**: Shows what's achievable with full training on this dataset
- **Comparison**: Our models trained on subset should approach this

### Why NOT Ensemble?

ENSEMBLE **Rejected** for this assignment because:
1. **Complexity**: Adds engineering overhead without demonstrating core understanding
2. **Assignment Focus**: Tests fine-tuning skills, not ensemble techniques
3. **Diminishing Returns**: Ensemble typically gives 1-2% F1 improvement
4. **Evaluation**: Harder to compare individual model contributions

  

## 3. Fine-tuning Approach: Best Practices

### 3.1 Learning Rate: 2e-5

**Why this value?**
- Standard for transformer fine-tuning (from BERT paper)
- Lower than typical supervised learning (1e-3 to 1e-4)
- Reason: Pretrained weights already good, need gentle updates

**Too high (>5e-5)**: Risk catastrophic forgetting  
**Too low (<1e-5)**: Slow convergence, might not learn task-specific features

### 3.2 Number of Epochs: 3

**Why 3 epochs?**
- NER typically needs fewer epochs than classification
- CoNLL-2003 converges quickly (2-4 epochs)
- More epochs = overfitting risk on small datasets

**Validation curve typically shows**:
- Epoch 1: Rapid improvement (0.65 → 0.78 F1)
- Epoch 2: Continued improvement (0.78 → 0.84 F1)
- Epoch 3: Plateau or slight improvement (0.84 → 0.86 F1)
- Epoch 4+: Overfitting risk

### 3.3 Batch Size: 4 with Gradient Accumulation

**Actual Configuration**:
  python
BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 4
# Effective batch size = 4 × 4 = 16
  

**Why this approach?**

1. **Memory Constraints**: Batch size 4 fits in most GPUs (even 8GB)
2. **Gradient Accumulation**: Simulates larger batch (16) without memory cost
3. **Optimization**: Larger effective batch size → more stable training

**Trade-offs**:
- Smaller batches: More noise, but can help generalization
- Larger batches: More stable, but might converge to sharp minima

### 3.4 Warmup: 10% of Training Steps

**Why warmup?**

  
Learning Rate Schedule:
    ^
    |     ╱────────────────╲
    |    ╱                   ╲
    |   ╱                     ╲
    |  ╱                       ╲
    | ╱                         ╲
    |╱                           ╲___
    +─────────────────────────────────> Steps
    ├───┤
    Warmup (10%)
  

**Benefits**:
1. **Stability**: Prevents early-stage instability from large gradients
2. **Better Convergence**: Allows model to "find its footing"
3. **Standard Practice**: Recommended in BERT/RoBERTa papers

### 3.5 Optimizer: AdamW with Weight Decay 0.01

**Why AdamW?**
- Adam with decoupled weight decay
- Better than SGD for transformers
- Prevents overfitting via regularization

**Weight Decay 0.01**:
- Standard value from BERT paper
- Balances learning vs regularization

  

## 4. Data Preprocessing: Label Alignment

### The Challenge

**Problem**: BERT uses WordPiece tokenization
  
Input:  "Washington"
BERT:   ["Wash", "##ington"]
Label:  B-LOC     ???
  

How do we assign labels to subword tokens?

### Our Solution

**Strategy**: Only label FIRST subword token
  python
Word: "Washington" → Label: B-LOC
Subwords: ["Wash", "##ington"]
Labels:   [B-LOC,  -100]
  

**Why `-100`?**
- PyTorch CrossEntropyLoss ignores `-100` by default
- Prevents counting same entity multiple times
- Standard practice in Hugging Face

### Implementation

  python
def tokenize_and_align_labels(examples, tokenizer):
    tokenized_inputs = tokenizer(
        examples['tokens'],
        truncation=True,
        is_split_into_words=True,
        max_length=512,
    )
    
    labels = []
    for i, label in enumerate(examples['ner_tags']):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        
        label_ids = []
        previous_word_idx = None
        
        for word_idx in word_ids:
            # Special tokens ([CLS], [SEP])
            if word_idx is None:
                label_ids.append(-100)
            # First subword token
            elif word_idx != previous_word_idx:
                label_ids.append(label[word_idx])
            # Subsequent subword tokens
            else:
                label_ids.append(-100)
                
            previous_word_idx = word_idx
        
        labels.append(label_ids)
    
    return labels
  

**Key Points**:
1.  Special tokens → `-100`
2.  First subword → actual label
3.  Other subwords → `-100`
4.  Prevents double-counting entities

  

## 5. Evaluation Strategy: Entity-Level Metrics

### Why `seqeval`?

**Problem with Token-Level Accuracy**:
  
True:  [O, B-PER, I-PER, O]
Pred:  [O, B-PER, O,     O]
  

Token accuracy = 75% (3/4 correct)  
But: We completely failed to recognize "PER" entity!

**Entity-Level Evaluation**:
- True Positive: Predicted entity matches ground truth (text + type)
- False Positive: Predicted entity not in ground truth
- False Negative: Ground truth entity not predicted

**Example**:
  
Text: "Tim Cook works at Apple"
True:  PER: "Tim Cook", ORG: "Apple"
Pred:  PER: "Tim Cook", ORG: "Apple"
Result: 2 TP, 0 FP, 0 FN → F1 = 1.0
  

### Metrics Reported

#### **1. Overall Metrics**
- **Precision**: Of predicted entities, how many are correct?
- **Recall**: Of true entities, how many did we find?
- **F1-Score**: Harmonic mean (2 × P × R) / (P + R)

#### **2. Per-Entity-Type Metrics**
- Separate P/R/F1 for PER, ORG, LOC, MISC
- Identifies which entity types model struggles with

#### **3. Support**
- Number of true entities for each type
- Helps interpret performance (low support = less reliable)

  

## 6. Baseline Comparison Strategy

### Purpose

**Why compare against pre-finetuned model?**

1. **Reality Check**: Are our results reasonable?
2. **Dataset Learning**: Shows full dataset potential
3. **Validation**: If we're close, our approach is correct
4. **Resource Trade-off**: Understand performance vs compute

### Expected Results

**With 1000 Training Samples**:
- Our models: F1 = 0.75-0.85
- Baseline: F1 = ~0.90
- Gap: ~5-15% (expected due to less training data)

**With Full Training Set**:
- Our models: F1 = 0.88-0.92
- Baseline: F1 = ~0.90
- Gap: Should be minimal or exceed baseline

### Interpretation

**If our best model's F1 is**:
- **≥ Baseline**: Excellent! Matched or exceeded
- **85-90% of baseline**: Good! Expected with subset
- **<80% of baseline**: Investigate:
  - Hyperparameter tuning needed?
  - Data quality issues?
  - Implementation bugs?

  

## 7. Tried to avoid the following common Pitfalls

###  Pitfall 1: Using Sequence Length > 512
**Problem**: BERT has max position embeddings of 512  
**Solution**: `max_length=512, truncation=True`

###  Pitfall 2: Labels on Special Tokens
**Problem**: [CLS], [SEP] shouldn't have entity labels  
**Solution**: Set to `-100` (ignored in loss)

###  Pitfall 3: Using Accuracy as Primary Metric
**Problem**: Most tokens are "O" → high accuracy even if entities are wrong  
**Solution**: Use F1-score (entity-level)

###  Pitfall 4: Ignoring Class Imbalance
**Problem**: O >>> B-PER/I-PER/etc. (~85% of tokens)  
**Solution**: Report per-class metrics, focus on entity F1

###  Pitfall 5: Not Handling Subword Tokens
**Problem**: Counting same entity multiple times  
**Solution**: Only label first subword, use `-100` for rest

###  Pitfall 6: Using HTML Forms in React
**Problem**: Artifacts don't support traditional forms  
**Solution**: N/A (this is for web artifacts, not relevant here)

  

## 8. Production Considerations

### What's Missing for Production?

1. **Cross-Validation**: K-fold CV for robust evaluation
2. **Hyperparameter Tuning**: Grid/random search
3. **Error Analysis**: Confusion matrix, error patterns
4. **Model Serving**: FastAPI/TorchServe wrapper
5. **Monitoring**: Drift detection, performance tracking
6. **Testing**: Unit tests, integration tests

### Recommended Next Steps

1. **Scale Up**: Train on full dataset
2. **Error Analysis**: Which entity types have lowest F1?
3. **Data Augmentation**: Synonym replacement, back-translation
4. **Ensemble**: Combine top 2-3 models
5. **Domain Adaptation**: Fine-tune on specific domain (medical, legal, etc.)

  

## 9. Key Takeaways

###  What We Did Well

1. **Proper Tokenization**: Handled subword alignment correctly
2. **Standard Hyperparameters**: Used proven values from literature
3. **Comprehensive Evaluation**: Entity-level metrics + per-type analysis
4. **Baseline Comparison**: Validated approach against strong baseline
5. **Modular Code**: Clean, reusable functions

###  Lessons Learned

1. **NER is Token Classification**: But evaluate at entity level
2. **Subword Tokenization is Tricky**: Must handle carefully
3. **Less Data ≠ Bad Results**: 1k samples can get 80%+ F1
4. **Pre-finetuned Models are Strong**: Hard to beat full training
5. **Speed-Accuracy Trade-off**: DistilBERT is great for production

  

## 10. References & Further Reading

### Papers
- [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805)
- [Introduction to the CoNLL-2003 Shared Task](https://aclanthology.org/W03-0419/)
- [RoBERTa: A Robustly Optimized BERT Pretraining Approach](https://arxiv.org/abs/1907.11692)

### Tutorials
- [Hugging Face NER Tutorial](https://huggingface.co/docs/transformers/tasks/token_classification)
- [seqeval Documentation](https://github.com/chakki-works/seqeval)

### Best Practices
- [How to Fine-Tune BERT for Text Classification](https://arxiv.org/abs/1905.05583)
- [Don't Stop Pretraining](https://arxiv.org/abs/2004.10964)

  

**Questions?** Contact the author or refer to inline code comments for implementation details.