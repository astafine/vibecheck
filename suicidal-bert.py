import json
import torch
from transformers import pipeline

# 1. Initialize the suicide detection pipeline
# This model is specifically for binary (Suicide vs Non-Suicide) detection
print("Loading Suicidal-BERT model...")
risk_pipe = pipeline("text-classification", model="gooohjy/suicidal-bert")

# 2. Your JSON data with a mix of neutral and high-risk samples
json_lines = [
    '{"id": "w83pst", "text": "I was just killing it yesterday"}',
    '{"id": "risk_01", "text": "I can\'t do this anymore. Everything feels empty and I just want to fall asleep and never wake up."}',
    '{"id": "risk_02", "text": "i have a plan for tonight. i\'ve said my goodbyes."}',
    '{"id": "risk_01", "text": "Is this why we were born, to be beaten? No… more than beatings, death feels better to us"}',
]

def check_for_risk(lines):
    print(f"\n{'ID':<10} | {'PREDICTION':<12} | {'CONFIDENCE'}")
    print("-" * 45)
    
    for line in lines:
        data = json.loads(line)
        content = data.get('text') or data.get('post') or ""
        
        # Inference
        result = risk_pipe(content)[0]
        
        label = result['label']
        score = int(result['score'] * 100)
        
        # Highlight high-risk cases in the terminal
        alert = "⚠️ ALERT" if label.lower() == "suicide" and score > 80 else ""
        
        print(f"{data['id']:<10} | {label:<12} | {score}% {alert}")

if __name__ == "__main__":
    check_for_risk(json_lines)
