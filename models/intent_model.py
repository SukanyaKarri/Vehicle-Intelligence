from groq import Groq
import os
from dotenv import load_dotenv


load_dotenv()

client = Groq(api_key=os.getenv("API_KEY"))
def detect_intent(text):
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", 
             "content": "Classify customer intent into one word only: insurance, repair, or general. Do not explain"},
            {"role": "user", "content": text}
        ]
    )
    intent=response.choices[0].message.content.strip().lower()
    
    if "insurance" in intent:
        return "insurance"
    elif "repair" in intent:
        return "repair"
    else:
        return "general"
    
    
    

