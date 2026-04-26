from fastapi import APIRouter
from pydantic import BaseModel
from groq import Groq
import os
import json

router = APIRouter()

class ChatRequest(BaseModel):
    message: str
    context: dict


# LLM function
from services.llm_explainer import generate_explanation  # adjust if needed


@router.post("/chat")
def chat(req: ChatRequest):
    try:
        message = req.message
        context = req.context or {}

        # ALWAYS keep context as dict
        context_str = json.dumps(context, indent=2)

        prompt = f"""
        Vehicle damage analysis:
        {context_str}

        User question:
        {message}

        Answer clearly based on the above analysis.
        """
        # old fucntion 
        client=Groq(api_key=os.getenv("API_KEY"))

        llm_response=client.chat.completions.create(
            model='llama-3.1-8b-instant',
            messages=[{"role":"user","content":prompt}]
        )

        response = llm_response.choices[0].message.content
        return {"reply": response}

    except Exception as e:
        return {"reply": f"Error: {str(e)}"}