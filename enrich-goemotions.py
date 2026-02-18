import pandas as pd
import torch
from transformers import pipeline
from tqdm import tqdm
from torch.utils.data import Dataset

# --- ADD THIS PART ---
# Utility for Batching
class ListDataset(Dataset):
    def __init__(self, texts): self.texts = texts
    def __len__(self): return len(self.texts)
    def __getitem__(self, i): return self.texts[i]
# ---------------------

# Setup Device
device = 0 if torch.cuda.is_available() else -1

# Setup Specialist for Suicide Detection
suicide_expert = pipeline(
    "text-classification", 
    model="gooohjy/suicidal-bert", 
    device=device,
    truncation=True, 
    max_length=512
)

# Load GoEmotions
print("Loading GoEmotions data...")
go_df = pd.read_csv("goemotions_full.csv").dropna(subset=['text'])

# Process Suicide Risk in Batches
print("Phase 2: Appending suicide_risk column to GoEmotions data...")
go_loader = ListDataset(go_df['text'].tolist())
risk_results = []

for out in tqdm(suicide_expert(go_loader, batch_size=32), total=len(go_loader)):
    # The specialist returns a single label
    risk_results.append(1.0 if out['label'] == 'suicide' else 0.0)

# Add column and Save Checkpoint
go_df['suicide_risk'] = risk_results
go_df.to_csv("goemotions_with_risk.csv", index=False)
print("Phase 2 Complete: saved to 'goemotions_with_risk.csv'")
