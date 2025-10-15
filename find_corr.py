import pandas as pd
import json

with open('training_set.json', 'r', encoding='utf-8') as file:
  data = json.load(file)

# Flatten data
rows = []
for item in data:
    row = {
        "works_count": item["works_count"],
        "cited_by_count": item["cited_by_count"],
        "relevance_score": item["relevance_score"],
        "2yr_mean_citedness": item["summary_stats"]["2yr_mean_citedness"],
        "h_index": item["summary_stats"]["h_index"],
        "i10_index": item["summary_stats"]["i10_index"],
        "bts": item["bts"]
    }
    rows.append(row)

df = pd.DataFrame(rows)

# Calculate correlation of each numeric column with 'bts'
correlations = df.corr()['bts']

print(correlations)
