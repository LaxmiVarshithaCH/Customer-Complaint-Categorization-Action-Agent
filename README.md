# 📘 Customer Complaint Categorization & Action Agent

This project is an **end-to-end Agentic AI** designed to analyze, categorize, and prioritize customer complaints, while also providing actionable recommendations for efficient resolution. 

It seamlessly integrates NLP, machine learning, vector search (ChromaDB), and LLM reasoning (Gemini API), all wrapped in a Streamlit dashboard with a FastAPI backend for robust performance.

---

## 🎯 Project Purpose

- **Automate** the categorization and prioritization of complaints.
- **Score urgency** using advanced NLP and business logic.
- **Recommend next actions** using an agentic pipeline with LLM refinement.
- **Provide a chat assistant** for interactive querying and complaint support.
- **Track history** and allow data upload for batch processing.

---

## 🗂️ Codebase Structure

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

### ⚙️ Getting Started

1. **Clone the repository:**
    ```bash
    git clone https://github.com/LaxmiVarshithaCH/Customer-Complaint-Categorization-Action-Agent.git
    cd Customer-Complaint-Categorization-Action-Agent
    ```
3. **Create a virtual environment (recommended):**
    ```bash
    python -m venv agenticaiv2venv
    source agenticaiv2venv/bin/activate   # On Mac/Linux
    agenticaiv2venv\Scripts\activate      # On Windows
    ```
5. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
6. **Train (optional):** Run `classifier.py` if retraining your own classifier.
7. **Start backend:**
   ```bash
   uvicorn main:app --reload
   ```
8. **Launch frontend:**
   ```bash
   streamlit run app.py
   ```
9. **Configure Gemini API key:**  
   Create a `.env` file with:  
   ```
   GEMINI_API_KEY=your_api_key_here
   ```
   
---

## ⚡ Performance Highlights

- **Low Latency:** Precomputed embeddings, ChromaDB search, and cached LLM responses ensure sub-second query times.
- **Memory Efficient:** Models and cached actions load once; large datasets processed in batches.
- **Smart Caching & KB(Knowledge Base):** Frequently used actions cached; ChromaDB enables fast semantic retrieval.
- **Scalable:** Handles thousands of complaints; backend supports horizontal scaling.
- **Reliable:** Duplicate detection, logging, and robust error handling maintain consistent performance.

---

## 🌐 System Architecture

Below is a high-level architecture diagram showing the data and request flow across the system:

```mermaid
flowchart TD
    subgraph Client UI
        A[Streamlit Frontend - app.py]
    end
    subgraph Backend API
        B[FastAPI Server - main.py]
        C[Agentic AI Pipeline - agentic_ai_pipeline.py]
    end
    subgraph Data & ML
        D[Category Classifier - DistilBERT]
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

### 1. `app.py` — Streamlit Dashboard

This file implements the **interactive frontend** for the complaint AI system.

#### Key Features:

- **Input:** Enter a single complaint or upload CSV/JSON files.
- **Results:** Shows category, urgency, RAG status, and suggested actions.
- **Details:** Click a complaint to see full info and recommendations.
- **Chat Assistant:** AI-powered chat for interactive guidance.
- **History:** View previously processed complaints.

#### UI Highlights:

- Gradient headers and cards
- Color-coded RAG badges
- Hover effects and responsive layout

---

### 2. `main.py` — 🚀 FastAPI Backend

The **backend API** serves as the bridge between the frontend and the intelligent pipeline.

#### Endpoints

- POST ```api/process_complaints``` — Categorize complaints, compute urgency, and suggest actions (single or batch).
- GET ```api/complaint_history``` — Retrieve previously logged complaints.
- POST ```api/chat``` — AI-powered chat for interactive support.

---

### 3. `agentic_ai_pipeline.py` — 🤖 Agentic AI Pipeline

This is the **heart of the intelligent complaint processing workflow**.

#### Main Responsibilities

- **Category Classification:** Uses a DistilBERT classifier (fine-tuned on 4-industries complaints dataset with 26 uniques categories) to predict complaint category.
- **Urgency Scoring:** Computes a sophisticated urgency index using:
  - Pretrained sentence embeddings
  - Urgent keyword matching
  - Sentiment scaling
  - Category weights
- **Red/Ambber/Green Status Assignment:** Dynamically determines Red/Amber/Green cutoffs based on data distribution.
- **Action Suggestion:**
  - Vector search (ChromaDB) for similar past actions
  - Action templates as fallback
  - Gemini LLM refinement for context-specific recommendations
- **Knowledge Base Update:** Adds new complaint-action pairs to ChromaDB if sufficiently novel.
- **History Logging:** Maintains a CSV log of processed complaints.

#### Data Pipeline Flow

```mermaid
flowchart LR
    A[Input Complaints - DataFrame]
    B[Classify Category]
    C[Score Urgency Index]
    D[Assign RAG Status]
    E[Fetch/Refine Actions - ChromaDB + Gemini]
    F[Log to History]
    G[Return Results]

    A --> B --> C --> D --> E --> F --> G

```

---

### 4. `urgency.py` — ⚡ Offline Urgency Data Preprocessing

A **utility script** for annotating datasets with urgency index and RAG status.

#### What it does

- Scales urgency and sentiment scores.
- Boosts urgency for certain keywords and categories.
- Assigns Red/Amber/Green status by threshold.

---

### 5. `urgency_scorer.py` — 🧮 Alternative Urgency Pipeline

Offers a **variant urgency scoring pipeline** using precomputed sentence embeddings.

- Loads a pretrained **SentenceTransformer** model.
- Integrates with classifier and ChromaDB.
- Suggests actions using Gemini LLM with caching and **knowledge base enrichment**.
- Supports logging and deduplication.

---

### 6. `classifier.py` — 🏷️ Complaint Category Classifier Training

Trains a **DistilBERT-based classifier** to categorize complaints.

#### Steps

1. Loads labeled training data.
2. Encodes texts via DistilBERT tokenizer.
3. Splits data into train/validation sets.
4. Defines a PyTorch dataset class.
5. Trains the model using Hugging Face Trainer.
6. Saves the model and the label encoder for inference.

---

### 7. `requirements.txt` — 📦 Dependencies

All required Python packages, including:

- Transformers, torch
- scikit-learn, pandas, numpy
- vaderSentiment, chromadb, sentence-transformers
- fastapi, uvicorn, pydantic, streamlit, requests
- openpyxl, python-dotenv, matplotlib, plotly, tqdm, joblib, nltk, spacy, evaluate, datasets, gunicorn

---

### 8. `input.json` / `output.json` — API Schema Specs

Describe the **input and output schema** for the complaint processing API.

#### Input Example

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

#### Output Example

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

## 🚩 Summary
- Autonomously reasons over complaints, refines actions, and updates the knowledge base
- Classifies complaints, scores urgency, and suggests next steps
- Combines ML, ChromaDB, Gemini LLM, and caching for fast, accurate results
- Streamlit UI with drilldowns, RAG indicators, and embedded chat assistant
- Handles single or bulk complaints with low latency and optimized memory use
- It is feasible. Easy to extend, integrate, and deploy

---

## 👥 Team

<table>
  <tr>
        <td align="center">
      <a href="https://github.com/LaxmiVarshithaCH">
        <img src="https://avatars.githubusercontent.com/LaxmiVarshithaCH" width="100px;" alt=""/>
        <br />
        <sub><b>Chennupalli Laxmi Varshitha</b></sub>
      </a>
      <br />
    </td>
    <td align="center">
      <a href="https://github.com/bharath943">
        <img src="https://avatars.githubusercontent.com/bharath943" width="100px;" alt=""/>
        <br />
        <sub><b>M Bharath Kumar Reddy</b></sub>
      </a>
      <br />
            <td align="center">
      <a href="https://github.com/bharath943">
        <img src="https://avatars.githubusercontent.com/bharath943" width="100px;" alt=""/>
        <br />
        <sub><b>K Venkata Sai Tejith</b></sub>
      </a>
      <br />
    </td>
  </tr>
</table>

---

**Enjoy fast, intelligent, and actionable complaint handling!**
