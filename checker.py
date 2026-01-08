import numpy as np
from datasets import load_dataset
import evaluate

from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    AutoConfig,
    Trainer,
    DataCollatorForTokenClassification,
)

# =====================================================
# CONFIG
# =====================================================
MODEL_NAME = "dbmdz/bert-large-cased-finetuned-conll03-english"
DATASET_NAME = "lhoestq/conll2003"
MAX_LEN = 128

# =====================================================
# LOAD DATASET
# =====================================================
dataset = load_dataset(DATASET_NAME)

# =====================================================
# LOAD MODEL & TOKENIZER
# =====================================================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForTokenClassification.from_pretrained(MODEL_NAME)
config = AutoConfig.from_pretrained(MODEL_NAME)

print("Model id2label:")
print(config.id2label)

# =====================================================
# EXPLICIT CoNLL-2003 BIO LABELS
# (Required due to datasets metadata changes)
# =====================================================
dataset_id2label = {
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

model_label2id = {v: k for k, v in config.id2label.items()}

# =====================================================
# MAP DATASET LABELS → MODEL LABEL IDS
# =====================================================
def remap_labels(example):
    example["labels"] = [
        model_label2id[dataset_id2label[tag]]
        for tag in example["ner_tags"]
    ]
    return example

dataset = dataset.map(remap_labels)

# =====================================================
# TOKENIZE & ALIGN LABELS (SUBWORD-AWARE)
# =====================================================
def tokenize_and_align_labels(examples):
    tokenized = tokenizer(
        examples["tokens"],
        is_split_into_words=True,
        truncation=True,
        max_length=MAX_LEN,
    )

    aligned_labels = []
    for i, labels in enumerate(examples["labels"]):
        word_ids = tokenized.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []

        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                label_ids.append(labels[word_idx])
            else:
                label_ids.append(-100)

            previous_word_idx = word_idx

        aligned_labels.append(label_ids)

    tokenized["labels"] = aligned_labels
    return tokenized

tokenized_dataset = dataset.map(
    tokenize_and_align_labels,
    batched=True,
    remove_columns=dataset["train"].column_names,
)

# =====================================================
# DATA COLLATOR (CRITICAL FOR TOKEN CLASSIFICATION)
# =====================================================
data_collator = DataCollatorForTokenClassification(
    tokenizer=tokenizer,
    padding=True,
)

# =====================================================
# METRIC
# =====================================================
metric = evaluate.load("seqeval")

def compute_metrics(p):
    predictions, labels = p
    predictions = np.argmax(predictions, axis=2)

    true_predictions = [
        [config.id2label[p] for p, l in zip(pred, lab) if l != -100]
        for pred, lab in zip(predictions, labels)
    ]

    true_labels = [
        [config.id2label[l] for p, l in zip(pred, lab) if l != -100]
        for pred, lab in zip(predictions, labels)
    ]

    results = metric.compute(
        predictions=true_predictions,
        references=true_labels,
    )

    return {
        "precision": results["overall_precision"],
        "recall": results["overall_recall"],
        "f1": results["overall_f1"],
    }

# =====================================================
# EVALUATE BASELINE MODEL
# =====================================================
trainer = Trainer(
    model=model,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

metrics = trainer.evaluate(tokenized_dataset["test"])

print("\nBaseline evaluation results:")
print(metrics)
