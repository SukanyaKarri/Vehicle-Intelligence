from groq import Groq
import os

client=Groq(api_key=os.getenv("API_KEY"))

def generate_explanation(report):
    prompt=f"""
    Vehicle Damage Report:
    {report}
    
    Explain in simple human language:
    -what happened
    -how serious it is
    -what user should do
   """
    
    response=client.chat.completions.create(    
        model="llama-3.1-8b-instant",
        messages=[{"role":"user","content":prompt}]
    )

    return response.choices[0].message.content