import pandas as pd

# Load all three
df1 = pd.read_csv("goemotions_1.csv")
df2 = pd.read_csv("goemotions_2.csv")
df3 = pd.read_csv("goemotions_3.csv")

# Combine them
full_go = pd.concat([df1, df2, df3], ignore_index=True)

# Remove rater-specific duplicates to get unique text examples
# We keep the first instance of each unique text
full_go_unique = full_go.drop_duplicates(subset=['text'])

print(f"Total raw rows: {len(full_go)}")
print(f"Total unique text rows: {len(full_go_unique)}")

# Save this as your new starting point
full_go_unique.to_csv("goemotions_full.csv", index=False)
