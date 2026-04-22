from groq import Groq
import os

client = Groq(api_key=os.getenv("API_KEY"))



def generate_explanation(report):
    safety_hint = "Not safe to drive" if report["overall_severity"] == "severe" else "Drive with caution"
    prompt = f"""
    You are an AI vehicle damage analyst.

    Use ONLY the provided data. Do NOT create placeholders.
    Do NOT write things like [list], [insert], or generic text.

    --- INPUT DATA ---
    Vehicle: {report['vehicle']}
    Damages: {report['damage_summary']}
    Damage Count: {report['damage_count']}
    Severity: {report['overall_severity']}
    Confidence: {report['severity_confidence']}
    Affected Parts: {report['affected_parts']}
    Estimated Cost: ₹{report['estimated_cost']}
    Accident: {report.get('accident_flag', False)}
    Cause: {report.get('cause', '')}
    Prevention Hint: {report.get('prevention_hint', '')}
    Safety_hint : {safety_hint}
    
    --- OUTPUT FORMAT (STRICT) ---

    Damage:
    - Mention exact damage types from input

    Severity:
    - Mention severity and confidence

    Safety:
    - Clearly say if safe to drive or not

    Action:
    - What should be done immediately

    Next Steps:
    - Practical next steps (repair / inspection)

    Insurance:
    - Whether to claim based on cost + severity

    Repair Time:
    - Give realistic estimate (e.g., 1–2 days, several days)

    Prevention:
    - Specific to detected damage (not generic advice)

    --- RULES ---
    - Max 1 line per section
    - No placeholders like [text]
    - No repetition
    - No generic statements
    - Must use given values
    """

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content