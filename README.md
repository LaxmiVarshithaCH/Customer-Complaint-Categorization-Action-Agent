# 📘 Customer Complaint Categorization & Action Agent

This project is an **end-to-end AI-driven system** for categorizing customer complaints, assessing their urgency, and recommending actions for efficient resolution. The solution combines **NLP**, **machine learning**, vector search (ChromaDB), and LLM-powered reasoning (Gemini API), bundled with a beautiful **Streamlit dashboard** and a robust **FastAPI backend**.

---

## 🎯 Project Purpose

- **Automate** the categorization and prioritization of complaints.
- **Score urgency** using advanced NLP and business logic.
- **Recommend next actions** using an agentic pipeline with LLM refinement.
- **Provide a chat assistant** for interactive querying and complaint support.
- **Track history** and allow data upload for batch processing.

---

# 🗂️ Codebase Structure

The project consists of several modules and files:

| File / Module                | Purpose                                                                 |
|------------------------------|------------------------------------------------------------------------|
| `app.py`                     | Frontend: Streamlit dashboard and chat widget                          |
| `main.py`                    | Backend: FastAPI API for processing and chat                           |
| `agentic_ai_pipeline.py`     | Main pipeline: category, urgency, action suggestion, logging           |
| `urgency.py`                 | Offline urgency computation and dataset labeling                       |
| `urgency_scorer.py`          | Alternative/older urgency scoring pipeline (with embeddings)           |
| `classifier.py`              | Training script for category classification model                      |
| `requirements.txt`           | Python package dependencies                                            |
| `input.json` / `output.json` | API I/O schema specs                                                   |

---

# 🌐 System Architecture

Below is a high-level architecture diagram showing the data and request flow across the system:

```mermaid
flowchart TD
    subgraph Client UI
        A[Streamlit Frontend (app.py)]
    end
    subgraph Backend API
        B[FastAPI Server (main.py)]
        C[Agentic AI Pipeline (agentic_ai_pipeline.py)]
    end
    subgraph Data & ML
        D[Category Classifier (DistilBERT)]
        E[Urgency Scorer & Embeddings]
        F[ChromaDB Vector Store]
        G[Gemini LLM API]
        H[Logs/Complaint History]
    end

    A-->|POST /process_complaints|B
    A-->|POST /chat|B
    A-->|GET /complaint_history|B
    B-->|Pipeline Processing|C
    C-->|Category Prediction|D
    C-->|Urgency Score|E
    C-->|Fetch/Store Actions|F
    C-->|LLM Suggestions|G
    C-->|Log Results|H
    B-->|Serve Results|A
```

---

# 1. `app.py` — 📊 Streamlit Dashboard

This file implements the **interactive frontend** for the complaint AI system.

### Key Features:
- **Modern UI:** Uses custom CSS for a professional look.
- **Single or Bulk Input:** Accepts single complaints or uploads (CSV/JSON).
- **Results Table:** Displays category, urgency, RAG (Red-Amber-Green), and suggested actions.
- **Detail Drilldown:** Click a complaint to view full details and recommendations.
- **Chat Assistant:** Embedded chat powered by Gemini LLM for contextual Q&A.
- **Complaint History:** Browse previously processed complaints.

### Core Logic Overview

- **Input Section:** Users can type a complaint or upload a file.
- **Backend Calls:** Submits input to the `/process_complaints` API.
- **Display Table:** Complaints are listed with computed fields and action buttons.
- **Detail Page:** Shows selected complaint with all fields and formatted recommendations.
- **Chat Widget:** Provides an intelligent, context-aware chat interface.
- **History View:** Fetches and displays log history via `/complaint_history` API.

### UI/UX Customizations

- **Gradient headers**
- **RAG badges** for urgency
- **Animated buttons and hover effects**
- **Responsive layouts**

---

# 2. `main.py` — 🚀 FastAPI Backend

The **backend API** serves as the bridge between the frontend and the intelligent pipeline.

### Endpoints

#### 1. Process Complaints

```api
{
    "title": "Process Complaints",
    "description": "Categorize, score urgency, and suggest actions for incoming complaints (single or batch).",
    "method": "POST",
    "baseUrl": "http://127.0.0.1:8000",
    "endpoint": "/process_complaints",
    "headers": [],
    "queryParams": [],
    "pathParams": [],
    "bodyType": "json",
    "requestBody": "[{\"text\": \"Payment not received.\"}]",
    "formData": [],
    "responses": {
        "200": {
            "description": "Complaints processed successfully",
            "body": "[{\"text\": \"Payment not received.\", \"predicted_category\": \"payment\", \"computed_urgency_index\": 0.68, \"RAG_status\": \"Amber\", \"Immediate_Attention\": false, \"suggested_action\": \"- Verify payment and resolve any discrepancies.\"}]"
        },
        "400": {
            "description": "Missing or empty complaint",
            "body": "{\"detail\": \"Complaint text cannot be empty\"}"
        }
    }
}
```

#### 2. Complaint History

```api
{
    "title": "Complaint History",
    "description": "Retrieve history of previously logged complaints.",
    "method": "GET",
    "baseUrl": "http://127.0.0.1:8000",
    "endpoint": "/complaint_history",
    "headers": [],
    "queryParams": [],
    "pathParams": [],
    "bodyType": "none",
    "requestBody": "",
    "formData": [],
    "responses": {
        "200": {
            "description": "Returns logged complaints",
            "body": "[{\"text\": \"...\", \"predicted_category\": \"...\", \"computed_urgency_index\": 0.81, \"...\": \"...\"}]"
        }
    }
}
```

#### 3. Chat Endpoint

```api
{
    "title": "Chat Assistant",
    "description": "Conversational endpoint for the intelligent complaint assistant.",
    "method": "POST",
    "baseUrl": "http://127.0.0.1:8000",
    "endpoint": "/chat",
    "headers": [],
    "queryParams": [],
    "pathParams": [],
    "bodyType": "json",
    "requestBody": "{\"message\": \"How can I file a complaint?\", \"history\": [[\"You\", \"Hi\"], [\"Agent\", \"Hello!\"]]}",
    "formData": [],
    "responses": {
        "200": {
            "description": "Agent response",
            "body": "{\"response\": \"To file a complaint, please describe your issue here.\"}"
        }
    }
}
```

---

# 3. `agentic_ai_pipeline.py` — 🤖 Agentic AI Pipeline

This is the **heart of the intelligent complaint processing workflow**.

### Main Responsibilities

- **Category Classification:** Uses a DistilBERT classifier (fine-tuned) to predict complaint category.
- **Urgency Scoring:** Computes a sophisticated urgency index using:
  - Pretrained sentence embeddings
  - Urgent keyword matching
  - Sentiment scaling
  - Category weights
- **RAG Status Assignment:** Dynamically determines Red/Amber/Green cutoffs based on data distribution.
- **Action Suggestion:**
  - Vector search (ChromaDB) for similar past actions
  - Action templates as fallback
  - Gemini LLM refinement for context-specific recommendations
- **Knowledge Base Update:** Adds new complaint-action pairs to ChromaDB if sufficiently novel.
- **History Logging:** Maintains a CSV log of processed complaints.

### Data Pipeline Flow

```mermaid
flowchart TD
    A[Input Complaints (DataFrame)]
    B[Classify Category]
    C[Score Urgency Index]
    D[Assign RAG Status]
    E[Fetch/Refine Actions (ChromaDB + Gemini)]
    F[Log to History]
    G[Return Results]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
```

---

# 4. `urgency.py` — ⚡ Offline Urgency Data Preprocessing

A **utility script** for annotating datasets with urgency index and RAG status.

### What it does

- Reads a CSV dataset of complaints.
- Scales urgency and sentiment scores.
- Boosts urgency for certain keywords and categories.
- Assigns RAG (Red/Amber/Green) status by threshold.
- Writes an updated CSV for downstream model training and analytics.

---

# 5. `urgency_scorer.py` — 🧮 Alternative Urgency Pipeline

Offers a **variant urgency scoring pipeline** using precomputed sentence embeddings.

- Loads a pretrained SentenceTransformer model.
- Integrates with classifier and ChromaDB.
- Suggests actions using Gemini LLM with caching and knowledge base enrichment.
- Supports logging and deduplication.

---

# 6. `classifier.py` — 🏷️ Complaint Category Classifier Training

Trains a **DistilBERT-based classifier** to categorize complaints.

### Steps

1. Loads labeled training data.
2. Encodes texts via DistilBERT tokenizer.
3. Splits data into train/validation sets.
4. Defines a PyTorch dataset class.
5. Trains the model using Hugging Face Trainer.
6. Saves the model and the label encoder for inference.

---

# 7. `requirements.txt` — 📦 Dependencies

All required Python packages, including:

- Transformers, torch
- scikit-learn, pandas, numpy
- vaderSentiment, chromadb, sentence-transformers
- fastapi, uvicorn, pydantic, streamlit, requests
- openpyxl, python-dotenv, matplotlib, plotly, tqdm, joblib, nltk, spacy, evaluate, datasets, gunicorn

---

# 8. `input.json` / `output.json` — API Schema Specs

Describe the **input and output schema** for the complaint processing API.

### Input Example

```json
[
  {
    "key": "text",
    "label": "Complaint Text",
    "description": "Customer complaint that needs categorization and action recommendation",
    "type": "string",
    "required": true,
    "inputTypes": ["json"]
  }
]
```

### Output Example

```json
[
  {
    "key": "predicted_category",
    "label": "Category",
    "description": "Predicted category of the complaint",
    "types": ["string", "json"]
  },
  {
    "key": "computed_urgency_index",
    "label": "Urgency",
    "description": "Numeric score representing the urgency of the complaint",
    "types": ["number", "json"]
  },
  {
    "key": "RAG_status",
    "label": "RAG",
    "description": "Red/Amber/Green status indicating priority",
    "types": ["string", "json"]
  },
  {
    "key": "Immediate_Attention",
    "label": "Attention",
    "description": "Whether the complaint requires immediate attention",
    "types": ["boolean", "json"]
  },
  {
    "key": "suggested_action",
    "label": "Suggestions",
    "description": "Action suggested by the agent to resolve the complaint",
    "types": ["string", "json"]
  }
]
```

---

# 🧩 How It All Fits Together

```mermaid
sequenceDiagram
    participant User
    participant UI as Streamlit (app.py)
    participant API as FastAPI (main.py)
    participant Pipeline as Agentic Pipeline (agentic_ai_pipeline.py)
    participant LLM as Gemini API

    User->>UI: Enter complaint or upload file
    UI->>API: POST /process_complaints
    API->>Pipeline: Process DataFrame
    Pipeline->>Pipeline: Classify, score, suggest, log
    Pipeline->>LLM: (if needed) Refine action via Gemini
    Pipeline-->>API: Return results
    API-->>UI: Results JSON
    UI-->>User: Display results, enable chat
```

---

# ⚙️ Getting Started

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Train (optional):** Run `classifier.py` if retraining your own classifier.
3. **Start backend:**
   ```bash
   uvicorn main:app --reload
   ```
4. **Launch frontend:**
   ```bash
   streamlit run app.py
   ```
5. **Configure Gemini API key:**  
   Create a `.env` file with:  
   ```
   GEMINI_API_KEY=your_api_key_here
   ```

---

# 📝 Best Practices & Notes

```card
{
  "title": "Production Tips",
  "content": "Secure your API keys, validate user input, and monitor logs for error patterns. LLM calls may incur cost and latency."
}
```

```card
{
  "title": "Extending the Pipeline",
  "content": "You can add more templates, improve urgency logic, or plug in more advanced LLMs as needed."
}
```

---

# 🚩 Summary

- **Powerful AI agent** for complaint understanding and triage
- **Full-stack:** From ML training to LLM refinement to user-facing dashboard
- **Flexible:** Easy to extend, integrate, and deploy

---

# 🙌 Contributing & Support

Questions? Suggestions? Open an issue or PR!

---

# 📄 License

MIT License (or as specified in your repository)

---

**Enjoy fast, intelligent, and actionable complaint handling!**
