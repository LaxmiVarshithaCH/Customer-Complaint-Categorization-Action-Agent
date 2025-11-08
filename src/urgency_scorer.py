import os
import pickle
import pandas as pd
import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from chromadb import Client
import numpy as np
from sentence_transformers import SentenceTransformer, util
import time
from vertexai.generative_models import GenerativeModel
from dotenv import load_dotenv
import google.genai as genai

os.environ["TOKENIZERS_PARALLELISM"] = "false"
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
action_cache = {}
existing_texts_cache = {}


class UrgencyScorer:
    def __init__(self, local_model_path="models/urgency_embedding_model_precomputed"):
        print(f"🔹 Loading precomputed urgency embedding model from '{local_model_path}'...")
        self.model = SentenceTransformer(local_model_path)
        print("✅ Model loaded successfully.\n")

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        print(f"🔹 Using precomputed embeddings for {len(df)} complaints...")
        return df  


classifier_path = './models/classifier'
device = "cuda" if torch.cuda.is_available() else "cpu"

model = DistilBertForSequenceClassification.from_pretrained(classifier_path)
model.to(device)
model.eval()
tokenizer = DistilBertTokenizerFast.from_pretrained(classifier_path)

with open(f'{classifier_path}/label_encoder.pkl', 'rb') as f:
    le = pickle.load(f)

def classify_text(text: str) -> str:
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        pred = torch.argmax(outputs.logits, dim=1).item()
    return le.inverse_transform([pred])[0]


chroma_client = Client()
collection = chroma_client.get_or_create_collection("complaint_actions")

action_templates = {
    "billing": "Verify payment details and issue refund if applicable.",
    "network_issue": "Check network logs and notify field engineers.",
    "service_activation": "Confirm SIM activation status and escalate if delayed.",
    "twitter_complaint": "Respond publicly on Twitter and log case internally.",
    "employee": "Forward to HR for verification and response.",
    "vendor": "Contact vendor and request status update.",
    "product": "Check product details and initiate replacement if needed.",
    "payment": "Verify payment and resolve any discrepancies.",
    "loans": "Check loan application status and communicate with customer.",
    "other": "Forward to appropriate support team."
}

for cat, action in action_templates.items():
    if not collection.get(ids=[cat])['ids']:
        collection.add(documents=[action], metadatas=[{"category": cat}], ids=[cat])


def get_action_with_cache(category: str, text: str) -> str:
    if text in action_cache:
        return action_cache[text]

    try:
        results = collection.query(query_texts=[text], where={"category": category}, n_results=1)
        base_action = results['documents'][0][0] if results['documents'][0] else action_templates.get(category, "No action defined")
    except Exception as e:
        print(f"[WARN] Chroma query failed: {e}")
        base_action = action_templates.get(category, "No action defined")

    try:
        prompt = (
            f"Complaint category: '{category}'\n"
            f"Complaint text: {text}\n"
            f"Base suggested action: {base_action}\n\n"
            f"Provide 1–2 concise professional suggestions for support agent."
        )
        response = client.models.generate_content(model="gemini-2.0-flash", contents=prompt)
        refined_action = response.text.strip()
    except Exception as e:
        print(f"[WARN] Gemini API failed: {e}")
        refined_action = base_action

    action_cache[text] = refined_action
    return refined_action

def add_to_kb(category: str, text: str, action: str):
    try:
        if category not in existing_texts_cache:
            results = collection.query(query_texts=["dummy"], where={"category": category}, n_results=100)
            existing_texts_cache[category] = [md.get('text', '') for md in results['metadatas'][0]] if results['metadatas'][0] else []

        if existing_texts_cache[category]:
            text_emb = urgency_scorer.model.encode(text, convert_to_tensor=True)
            existing_embs = urgency_scorer.model.encode(existing_texts_cache[category], convert_to_tensor=True)
            if util.cos_sim(text_emb, existing_embs).max().item() >= 0.85:
                return 

        doc_id = f"{category}_{abs(hash(text))}"
        collection.add(documents=[action], metadatas=[{"category": category, "text": text}], ids=[doc_id])
        existing_texts_cache[category].append(text)
    except Exception as e:
        print(f"[WARN] add_to_kb failed for text='{text}': {e}")

LOG_FILE = "logs/complaint_log.csv"
def log_complaints(df: pd.DataFrame):
    try:
        if os.path.exists(LOG_FILE):
            history_df = pd.read_csv(LOG_FILE)
        else:
            history_df = pd.DataFrame(columns=df.columns.tolist() + ["timestamp"])

        new_df = df[~df['text'].isin(history_df['text'])]
        if not new_df.empty:
            new_df['timestamp'] = pd.Timestamp.now()
            updated_df = pd.concat([history_df, new_df], ignore_index=True)
            updated_df.to_csv(LOG_FILE, index=False)
            print(f"✅ Logged {len(new_df)} new complaints.")
        else:
            print("⚠️ No new complaints to log (duplicates detected).")
    except Exception as e:
        print(f"[WARN] log_complaints failed: {e}")

# -----------------------------
# Pipeline
# -----------------------------
# def run_agent_pipeline(df: pd.DataFrame) -> pd.DataFrame:
#     # 1️⃣ Classify categories
#     df['predicted_category'] = df['text'].apply(classify_text)

#     # 2️⃣ Use precomputed urgency
#     df = urgency_scorer.run(df)

#     # 3️⃣ Get actions (Gemini + caching)
#     actions = []
#     for _, row in df.iterrows():
#         action = get_action_with_cache(row['predicted_category'], row['text'])
#         actions.append(action)
#         add_to_kb(row['predicted_category'], row['text'], action)

#     df['suggested_action'] = actions

#     # 4️⃣ Log new complaints
#     log_complaints(df[['text', 'predicted_category', 'computed_urgency_index', 'RAG_status', 'Immediate_Attention', 'suggested_action']])

#     return df
def run_agent_pipeline(df: pd.DataFrame) -> pd.DataFrame:

    df = df.reset_index().rename(columns={"index": "ID"})
    df['predicted_category'] = df['text'].apply(classify_text)
    df = urgency_scorer.run(df)
    actions = []
    for _, row in df.iterrows():
        action = get_action_with_cache(row['predicted_category'], row['text'])
        actions.append(action)
        add_to_kb(row['predicted_category'], row['text'], action)

    df['Suggestions'] = actions
    output_df = pd.DataFrame({
        "ID": df["ID"],
        "Complaint": df["text"],
        "Category": df["predicted_category"],
        "Urgency": df["computed_urgency_index"],
        "RAG": df["RAG_status"],
        "Attention": df["Immediate_Attention"],
        "Suggestions": df["Suggestions"]
    })
    log_complaints(output_df)

    return output_df

urgency_scorer = UrgencyScorer(local_model_path="models/urgency_embedding_model_precomputed")
