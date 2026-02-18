import torch
import torch.nn as nn
import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    TrainingArguments, 
    Trainer,
    DataCollatorWithPadding
)
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    # 1. Convert logits to probabilities
    probs = 1 / (1 + np.exp(-logits))
    
    # 2. Threshold and FORCE to integer (0 or 1)
    predictions = (probs > 0.5).astype(int)
    
    # 3. FORCE labels to integer as well, just in case they are floats
    labels = labels.astype(int)
    
    # 4. Calculate metrics
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, 
        predictions, 
        average='samples', 
        zero_division=0
    )
    
    # Simple accuracy for multi-label (all labels must match exactly)
    acc = accuracy_score(labels, predictions)
    
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }






# 1. Configuration
MODEL_NAME = "SamLowe/roberta-base-go_emotions"
DATA_PATH = "master_29_emotions.csv"
OUTPUT_DIR = "./mental-health-roberta-v1"

# Define the 29 labels in exact order
#labels_29 = [
#    'admiration', 'amusement', 'anger', 'annoyance', 'approval', 'caring', 
#    'confusion', 'curiosity', 'disinterest', 'disappointment', 'disapproval', 
#    'disgust', 'embarrassment', 'excitement', 'fear', 'gratitude', 'grief', 
#    'joy', 'love', 'nervousness', 'optimism', 'pride', 'realization', 
#    'relief', 'remorse', 'sadness', 'surprise', 'neutral', 'suicide_risk'
#]

# 2. Load and Prepare Data
df = pd.read_csv(DATA_PATH).dropna(subset=['text'])
labels_29 = [col for col in df.columns if col != 'text']
dataset = Dataset.from_pandas(df)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
# 1. Update the preprocess_function to be extremely explicit
def preprocess_function(examples):
    # Tokenization
    encoding = tokenizer(
        examples["text"], 
        truncation=True, 
        max_length=512, 
        padding=False 
    )
    
    # Create the 29-label matrix
    # We do this by iterating through the batch size
    batch_size = len(examples["text"])
    labels_batch = []
    for i in range(batch_size):
        row_labels = [float(examples[col][i]) for col in labels_29]
        labels_batch.append(row_labels)
    
    encoding["labels"] = labels_batch
    return encoding

# 2. Update the .map() call to avoid the 'fingerprint' error
tokenized_ds = dataset.map(
    preprocess_function, 
    batched=True, 
    # Use dataset.column_names instead of df.columns
    remove_columns=dataset.column_names,
    # This prevents the specific fingerprint comparison causing the error
    load_from_cache_file=False 
)


# 3. Modify Model for 29 Outputs
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, 
    num_labels=29, 
    ignore_mismatched_sizes=True # This allows us to resize the 28-head to 29
)

# 4. Training Arguments
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    eval_strategy="steps",
    eval_steps=500,
    save_strategy="steps",
    save_steps=500,
    save_total_limit=3,
    learning_rate=2e-5,
    num_train_epochs=3,
    weight_decay=0.01,
    load_best_model_at_end=True,
    fp16=True, # Use Mixed Precision for faster training on GPU
    logging_steps=100,

    # 1. INCREASE BATCH SIZE (The most effective change)
    # Start at 64. If VRAM is still low, try 128.
    per_device_train_batch_size=64,
    per_device_eval_batch_size=64,


    # 3. USE MORE CPU WORKERS
    # This stops the GPU from waiting for the CPU to finish tokenizing.
    # Rule of thumb: number of CPU cores or at least 4.
    dataloader_num_workers=6,
    )

print("Splitting data...")
final_split = tokenized_ds.train_test_split(test_size=0.1)
# 2. Safety Check: Print what is actually inside
print(f"Dataset structure: {final_split}")

# 5. Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=final_split["train"],
    eval_dataset=final_split["test"],
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    compute_metrics=compute_metrics,

)

# 6. Start Training
print("Starting fine-tuning on 29-column dataset...")
#trainer.train()
trainer.train(resume_from_checkpoint=True)

# 7. Save the final model
trainer.save_model(OUTPUT_DIR)
print(f"Model saved to {OUTPUT_DIR}")
