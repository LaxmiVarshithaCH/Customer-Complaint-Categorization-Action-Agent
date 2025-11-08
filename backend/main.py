from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Union
import pandas as pd
from backend.agentic_ai_pipeline import run_agent_pipeline

app = FastAPI()
class ComplaintRequest(BaseModel):
    text: str

@app.post("/process_complaints")
async def process_complaints(
    req: Union[ComplaintRequest, List[ComplaintRequest]]
):
    try:
        if isinstance(req, ComplaintRequest):
            complaints = [req.dict()]
        else:
            complaints = [r.dict() for r in req]
        for c in complaints:
            if not c["text"].strip():
                raise HTTPException(status_code=400, detail="Complaint text cannot be empty")

        df = pd.DataFrame(complaints)

        results_df = run_agent_pipeline(df)

        results = results_df.to_dict(orient="records")
        for r in results:
            r["text"] = str(r["text"])
            r["predicted_category"] = str(r["predicted_category"])
            r["computed_urgency_index"] = float(r["computed_urgency_index"])
            r["RAG_status"] = str(r["RAG_status"])
            r["Immediate_Attention"] = bool(r["Immediate_Attention"])
            r["suggested_action"] = str(r["suggested_action"])

        return results

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

import pandas as pd
import os

@app.get("/complaint_history")
async def complaint_history():
    if os.path.exists("logs/complaint_log.csv"):
        df = pd.read_csv("logs/complaint_log.csv")
        return df.to_dict(orient="records")
    return []

from fastapi import FastAPI
from pydantic import BaseModel
from google import genai
from google.genai import types
from dotenv import load_dotenv
load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

class ChatRequest(BaseModel):
    message: str
    history: list = []  

@app.post("/chat")
async def chat(req: ChatRequest):
    chat_history = ""
    for sender, msg in req.history:
        role = "User" if sender == "You" else "Agent"
        chat_history += f"{role}: {msg}\n"
    chat_history += f"User: {req.message}\nAgent:"

    prompt = f"""
You are an intelligent Complaint Resolution Assistant.
You can chat naturally and remember context.
When the user mentions a complaint, classify it and provide the next steps.
When they chat casually, just respond naturally.

Conversation so far:
{chat_history}
    """

    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=[prompt],
        config=types.GenerateContentConfig(
            temperature=0.7,
            top_p=0.9
        )
    )

    reply = response.text.strip()
    return {"response": reply}
