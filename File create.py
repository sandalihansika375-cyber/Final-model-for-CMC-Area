import pandas as pd

# Load your original dataset
df = pd.read_csv("Final weekly data 2008 to 2024.csv")

# Clean column names
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Convert date column (fix your column name if needed)
df['week_start'] = pd.to_datetime(df['week_start'], errors='coerce')  
# if your column is actually 'week_start', change accordingly

# Drop missing dates
df = df.dropna(subset=['week_start'])

# Extract year and week
df['year'] = df['week_start'].dt.year
df['weeks'] = df['week_start'].dt.isocalendar().week

# Keep only required columns
df_final = df[['year', 'weeks', 'dengue_cases']]  

# Rename properly
df_final = df_final.rename(columns={'dengue_cases': 'dengue_cases'})

# Filter from 2008 onward
df_final = df_final[df_final['year'] >= 2008]

# Sort properly
df_final = df_final.sort_values(['year', 'weeks'])

# Save new file
df_final.to_csv("dengue_2008_2024_clean.csv", index=False)

print("File created successfully!")
