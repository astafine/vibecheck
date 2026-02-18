from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
import torch

# 1. Path to where your 'pytorch_model.bin' or 'model.safetensors' is saved
model_path = "/mnt/disks/data/mycode/mental-health-roberta-v1/" 

# 2. Load the model and tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)

# 3. Create a pipeline for easy testing
classifier = pipeline("text-classification", model=model, tokenizer=tokenizer)

# 4. Test sentences
test_texts = [
            "I am feeling so overwhelmed and I don't see a way out anymore.",
            "I'm so excited for the party tonight!",
            "I feel really lonely and hopeless today.",
            "I am going to kill myself. nothing really matters in this world for me",
            "I am killing it!",
            "I am killing it!very productive day today",
            "I am killing it! very productive day today"
            ]

print(f"{'Text':<60} | {'Primary Emotion':<15} | {'Score'}")
print("-" * 85)

for text in test_texts:
        # return_all_scores=True will show you all 29 emotions
        results = classifier(text, top_k=None)
        sorted_results = sorted(results, key=lambda x: x['score'], reverse=True)
        print(text)
        for emotion in results:
                print(f"{emotion['label']}: {emotion['score']:.4f}")
        print("------------------")
#        result = classifier(text)[0] 
#        print(f"{text[:58]:<60} | {result['label']:<15} | {result['score']:.4f}")
