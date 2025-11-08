import pandas as pd
from sklearn.preprocessing import MinMaxScaler

INPUT_FILE = "datasets/merged_dataset2.csv"
OUTPUT_FILE = "dataset_with_urgency_score.csv"

URGENT_KEYWORDS = [
    "fraud", "legal", "danger", "emergency", "lawsuit", "sue",
    "freezing", "abuse", "attack", "threat", "stolen", "hacked"
]

CATEGORY_BOOST = {
    "legal": 0.5,
    "payment": 0.4,
    "vendor": 0.1,
    "employee": 0.0,
    "Debt collection": 0.3,
    "Faulty": 0.2,
    "network_issue": 0.2,
    "billing": 0.1,
    "product": 0.05
}

WEIGHT_URGENCY = 0.25
WEIGHT_SENTIMENT = 0.5

df = pd.read_csv(INPUT_FILE)
df['keywords'] = df['keywords'].fillna('')
df['text_combined'] = df['text'] + " " + df['keywords']


scaler = MinMaxScaler()
df[['urgency_scaled', 'sentiment_scaled']] = scaler.fit_transform(
    df[['urgency_score', 'sentiment']]
)
df['urgency_index'] = df['urgency_scaled'] * WEIGHT_URGENCY + df['sentiment_scaled'] * WEIGHT_SENTIMENT

def boost_urgency(row):
    text = str(row['text_combined']).lower()
    boost = 0.0
    
    if any(word in text for word in URGENT_KEYWORDS):
        boost += 0.4
    

    boost += CATEGORY_BOOST.get(row['category'], 0.0)

    return min(row['urgency_index'] + boost, 1.0)

df['urgency_index'] = df.apply(boost_urgency, axis=1)


def assign_rag(value):
    if value >= 0.7:
        return 'Red'
    elif value >= 0.45:
        return 'Amber'
    else:
        return 'Green'

df['RAG_status'] = df['urgency_index'].apply(assign_rag)


df['Immediate_Attention'] = df['RAG_status'].apply(lambda x: True if x == 'Red' else False)


df.to_csv(OUTPUT_FILE, index=False)
print(f"✅ Updated dataset saved to {OUTPUT_FILE}")


print("=== RAG Distribution ===")
print(df['RAG_status'].value_counts())
print("\n=== Sample Data ===")
print(df[['text', 'category', 'urgency_score', 'sentiment', 'urgency_index', 'RAG_status', 'Immediate_Attention']].head(10))
