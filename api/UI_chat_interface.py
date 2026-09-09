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

        # Use Groq client but default to the supported model
        client = Groq(api_key=os.getenv("API_KEY"))

        model_name = 'openai/gpt-oss-20b'  # updated from retired llama model

        try:
            llm_response = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}]
            )
        except Exception as e:
            # If the requested model is not available, return a helpful error
            err_str = str(e)
            if 'model_not_found' in err_str or '404' in err_str:
                # Try a safe fallback or return instructive error
                fallback = 'openai/gpt-oss-20b'
                if fallback != model_name:
                    try:
                        llm_response = client.chat.completions.create(
                            model=fallback,
                            messages=[{"role": "user", "content": prompt}]
                        )
                    except Exception as e2:
                        return {"reply": f"LLM call failed: {str(e2)}"}
                else:
                    return {"reply": f"LLM model missing: {err_str}. Please update the model in the code or configure a supported model in Secrets Manager."}
            else:
                return {"reply": f"LLM call failed: {err_str}"}

        response = llm_response.choices[0].message.content
        return {"reply": response}

    except Exception as e:
        return {"reply": f"Error: {str(e)}"}
