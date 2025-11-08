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
    def __init__(self, local_model_path: str = "models/urgency_embedding_model"):
        print(f"🔹 Loading embedding model from '{local_model_path}'...")
        self.model = SentenceTransformer(local_model_path)
        print("✅ Model loaded successfully.\n")

        self.category_weights = {
            "payment": 1.0,
            "legal": 0.9,
            "network": 0.85,
            "twitter_complaint": 0.8,
            "employee": 0.7,
            "vendor": 0.6
        }

        self.urgent_keywords = [
            "urgent", "immediately", "help", "asap", "refund",
            "complaint", "angry", "issue", "delay", "problem",
            "not working", "emergency", "fraud", "cold", "freezing"
        ]

        self.sentiment_weight = 0.5
        self.keyword_weight = 0.3
        self.embedding_weight = 0.2

    def keyword_score(self, text: str):
        text_lower = text.lower()
        matches = sum(k in text_lower for k in self.urgent_keywords)
        return min(1.0, matches / 3)

    def embedding_similarity(self, text: str):
        prototype = [
            "urgent help needed",
            "immediate refund required",
            "critical issue unresolved",
            "angry customer complaint"
        ]
        text_emb = self.model.encode(text, convert_to_tensor=True)
        proto_embs = self.model.encode(prototype, convert_to_tensor=True)
        sim_scores = util.cos_sim(text_emb, proto_embs)
        return float(sim_scores.max().item())

    def compute_score(self, row):
        base_sentiment = row.get("sentiment_scaled", 0.5)
        category = str(row.get("category", "")).lower()
        category_weight = self.category_weights.get(category, 0.5)
        text = str(row.get("text", ""))

        k_score = self.keyword_score(text)
        e_score = self.embedding_similarity(text)

        urgency_index = (
            self.sentiment_weight * base_sentiment +
            self.keyword_weight * k_score +
            self.embedding_weight * e_score
        ) * category_weight

        return round(min(1.0, urgency_index), 3)

    def assign_status_dynamic(self, df, red_percentile=90, amber_percentile=60):
        red_threshold = np.percentile(df["computed_urgency_index"], red_percentile)
        amber_threshold = np.percentile(df["computed_urgency_index"], amber_percentile)

        def assign(score):
            if score >= red_threshold:
                return "Red", True
            elif score >= amber_threshold:
                return "Amber", False
            else:
                return "Green", False

        results = df["computed_urgency_index"].apply(assign)
        df["RAG_status"], df["Immediate_Attention"] = zip(*results)
        print(f"🔹 Dynamic thresholds applied: Red >= {red_threshold:.3f}, Amber >= {amber_threshold:.3f}")
        return df

    def run(self, df):
        print(f"🔹 Processing {len(df)} complaints...")
        start_time = time.time()

        df["computed_urgency_index"] = df.apply(self.compute_score, axis=1)
        df = self.assign_status_dynamic(df)

        print(f"✅ Completed in {round(time.time() - start_time, 2)} seconds.")
        return df

classifier_path = './models/classifier'
device = "cuda" if torch.cuda.is_available() else "cpu"

model = DistilBertForSequenceClassification.from_pretrained(classifier_path)
model.to(device)
model.eval()
tokenizer = DistilBertTokenizerFast.from_pretrained(classifier_path)

with open(f'{classifier_path}/label_encoder.pkl', 'rb') as f:
    le = pickle.load(f)


urgency_scorer = UrgencyScorer(local_model_path="models/urgency_embedding_model")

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
    "money transfer, virtual currency, or money service": "Investigate the transaction, verify authenticity, and guide the customer on safe transfer procedures.",
    "other": "Forward to appropriate support team.",
    "Checking or savings account or service": (
    "Verify the account details and transaction history. "
    "Assist the customer with account-related issues such as balance discrepancies, service requests, or access problems. "
    "Escalate to the relevant banking team if specialized intervention is required."
)
}

for cat, action in action_templates.items():
    if not collection.get(ids=[cat])['ids']:
        collection.add(documents=[action], metadatas=[{"category": cat}], ids=[cat])


def classify_text(text: str) -> str:
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        pred = torch.argmax(outputs.logits, dim=1).item()
    return le.inverse_transform([pred])[0]


import re
def get_action(category: str, text: str) -> str:
    """Fetch base action from Chroma and refine with Gemini API, returning only plain suggestions."""
    try:
        results = collection.query(
            query_texts=[text],
            n_results=1,
            where={"category": category}
        )
        base_action = (
            results['documents'][0][0]
            if results['documents'][0]
            else action_templates.get(category, "No action defined")
        )

        prompt = (
            f"Complaint category: '{category}'\n"
            f"Complaint text: {text}\n"
            f"Base suggested action: {base_action}\n\n"
            "Provide 1-2 concise, professional suggestions for a support agent. "
            "Return ONLY the suggestions themselves, as full sentences. "
            "Do NOT include headings, bullet points, numbers, or any introductory text."
        )

        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt
        )

        lines = [line.strip() for line in response.text.splitlines() if line.strip()]
        final_action = " ".join(lines) 

        return final_action

    except Exception as e:
        print(f"[WARN] Gemini refinement failed: {e}")
        return base_action

from sentence_transformers import util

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


import pandas as pd
import os
from datetime import datetime

LOG_FILE = "logs/complaint_log.csv"

def log_complaints(df: pd.DataFrame):
    try:
        if os.path.exists(LOG_FILE):
            history_df = pd.read_csv(LOG_FILE)
        else:
            history_df = pd.DataFrame(columns=df.columns.tolist() + ["timestamp"])

        new_df = df[~df['text'].isin(history_df['text'])]
        if not new_df.empty:
            new_df['timestamp'] = datetime.now()
            updated_df = pd.concat([history_df, new_df], ignore_index=True)
            updated_df.to_csv(LOG_FILE, index=False)
            print(f"✅ Logged {len(new_df)} new complaints.")
        else:
            print("⚠️ No new complaints to log (duplicates detected).")
    except Exception as e:
        print(f"[WARN] log_complaints failed: {e}")

def get_action_with_cache(category: str, text: str) -> str:
    if text in action_cache:
        return action_cache[text]

    base_action = None
    try:
        results = collection.query(query_texts=[text], where={"category": category}, n_results=1)
        if results['documents'][0]:
            base_action = results['documents'][0][0]
        elif category in action_templates:
            base_action = action_templates[category]
    except Exception as e:
        print(f"[WARN] Chroma query failed: {e}")
        if category in action_templates:
            base_action = action_templates[category]

    prompt = (
        f"Complaint category: '{category}'\n"
        f"Complaint text: {text}\n"
        f"Base suggested action: {base_action if base_action else 'No base action available'}\n\n"
        "Provide 3 concise professional suggestions for a support agent. "
        "Return ONLY the suggestions as full sentences. "
        "Each suggestion must start on a new line with a dash (-). "
        "Do NOT include headings, numbers, or any introductory text."
    )

    try:
        response = client.models.generate_content(model="gemini-2.0-flash", contents=prompt)
        raw_text = response.text.strip()

        import re
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', raw_text) if s.strip()]
        bullets = [f"- {s}" for s in sentences[:3]]  
        refined_action = "\n".join(bullets)

    except Exception as e:
        print(f"[WARN] Gemini API failed: {e}")
        refined_action = f"- {base_action}" if base_action else "- Forward to support team for investigation."

    action_cache[text] = refined_action
    return refined_action


def run_agent_pipeline(df: pd.DataFrame) -> pd.DataFrame:

    df['predicted_category'] = df['text'].apply(classify_text)

    df = urgency_scorer.run(df)
    actions = []
    for _, row in df.iterrows():
        action = get_action_with_cache(row['predicted_category'], row['text'])
        actions.append(action)

        add_to_kb(row['predicted_category'], row['text'], action)

    df['suggested_action'] = actions

    log_complaints(df[['text', 'predicted_category', 'computed_urgency_index', 'RAG_status', 'Immediate_Attention', 'suggested_action']])

    return df
