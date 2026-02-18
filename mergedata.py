import pandas as pd

# 1. Define the Master Column List (The "Schema")
emotions_28 = [
    'admiration', 'amusement', 'anger', 'annoyance', 'approval', 'caring', 
    'confusion', 'curiosity', 'desire', 'disappointment', 'disapproval', 
    'disgust', 'embarrassment', 'excitement', 'fear', 'gratitude', 'grief', 
    'joy', 'love', 'nervousness', 'optimism', 'pride', 'realization', 
    'relief', 'remorse', 'sadness', 'surprise', 'neutral'
]
final_columns = ['text'] + emotions_28 + ['suicide_risk']

# 2. Load the enriched files
print("Loading datasets...")
df_sui = pd.read_csv("suicide_with_emotions.csv")
df_go = pd.read_csv("goemotions_with_risk.csv")

# 3. Clean and Filter
# We only want the columns in our final_columns list
# Any extra columns (like 'class' from the suicide csv) will be dropped here
df_sui_clean = df_sui[final_columns]
df_go_clean = df_go[final_columns]

# 4. Merge
print(f"Merging {len(df_sui_clean)} suicide rows with {len(df_go_clean)} emotion rows...")
master_df = pd.concat([df_sui_clean, df_go_clean], axis=0, ignore_index=True)

# 5. Shuffle
# frac=1 means "sample 100% of the data", which effectively shuffles the whole thing
master_df = master_df.sample(frac=1, random_state=42).reset_index(drop=True)

# 6. Save the Master Training Set
master_df.to_csv("master_29_emotions.csv", index=False)

print("---")
print(f"Success! Master file created: master_29_emotions.csv")
print(f"Total rows: {len(master_df)}")
print(f"Total columns: {len(master_df.columns)} (Text + 28 Emotions + Suicide Risk)")
