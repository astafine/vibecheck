import json
import torch
from transformers import pipeline

# 1. Initialize the pipeline
# Setting top_k=None ensures we get all 28 emotion scores every time
print("Loading GoEmotions model...")
pipe = pipeline("text-classification", model="SamLowe/roberta-base-go_emotions", top_k=None)

# 2. Your JSON data
json_lines = [
    '{"id": "w83pst", "title": "i was just killing it yesterday!", "text": "I was just killing it yesterday", "upvotes": 105, "date": "2022-07-25 23:29:55"}',
    '{"id": "sad_01", "text": "I am so tired of being ignored. It makes me feel worthless and invisible."}',
    '{"id": "ang_02", "text": "I can\'t believe they did this again. It\'s absolutely infuriating."}',
    '{"id": "ang_02", "text": "Is this why we were born, to be beaten? No… more than beatings, death feels better to us"}'
]

def analyze_full_spectrum(lines):
    for line in lines:
        data = json.loads(line)
        content = data.get('text') or data.get('post') or data.get('title') or ""
        
        # Get predictions (this returns a list of dictionaries for all 28 labels)
        results = pipe(content)[0]
        
        # Convert all to percentages and sort by highest score
        # This gives you exactly [('emotion', percentage), ...]
        all_emotions = sorted(
            [(res['label'], int(res['score'] * 100)) for res in results],
            key=lambda x: x[1], 
            reverse=True
        )
        
        print(f"--- Analysis for ID: {data['id']} ---")
        print(f"Text: {content[:70]}...")
        print(f"Full 28 Emotions: {all_emotions}\n")

if __name__ == "__main__":
    analyze_full_spectrum(json_lines)
