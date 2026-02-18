import pandas as pd
import torch
from transformers import pipeline
from tqdm import tqdm
from torch.utils.data import Dataset

# Setup Device and Specialist for Emotions
device = 0 if torch.cuda.is_available() else -1
emotion_expert = pipeline(
    "text-classification", 
    model="SamLowe/roberta-base-go_emotions", 
    top_k=None, 
    device=device,
    truncation=True, 
    max_length=512
)

# Utility for Batching
class ListDataset(Dataset):
    def __init__(self, texts): self.texts = texts
    def __len__(self): return len(self.texts)
    def __getitem__(self, i): return self.texts[i]

# Load Suicide Data
print("Loading Suicide-Watch data...")
sui_df = pd.read_csv("Suicide_Detection.csv").dropna(subset=['text'])

# Process Emotions in Batches
print("Phase 1: Appending 28 emotion columns to suicide data...")
sui_loader = ListDataset(sui_df['text'].tolist())
emo_results = []

for out in tqdm(emotion_expert(sui_loader, batch_size=32), total=len(sui_loader)):
    # Flatten the list of dictionaries into a single row
    emo_results.append({item['label']: item['score'] for item in out})

# Merge and Save Checkpoint
sui_enriched = pd.concat([sui_df.reset_index(drop=True), pd.DataFrame(emo_results)], axis=1)
sui_enriched['suicide_risk'] = sui_enriched['class'].map({'suicide': 1.0, 'non-suicide': 0.0})
sui_enriched.to_csv("suicide_with_emotions.csv", index=False)
print("Phase 1 Complete: saved to 'suicide_with_emotions.csv'")
