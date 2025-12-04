from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os, json, re
from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

app = FastAPI(title="ATS Resume & JD Match Engine")

class ResumeScore(BaseModel):
    skills_score: int
    experience_score: int
    keywords_score: int
    formatting_score: int
    total: int

class JDMatchScore(BaseModel):
    skill_match: int
    experience_match: int
    keyword_match: int
    overall_match: int

class ATSResponse(BaseModel):
    resume_score: ResumeScore
    job_description_match_score: JDMatchScore
    skills_detected: list
    skills_matched: list
    skills_missing: list
    message: str

class ATSRequest(BaseModel):
    resume: str
    job_description: str


PROMPT = """
You are a deterministic ATS scoring engine.

Return ONLY JSON in this exact format:

{{
  "resume_score": {{
    "skills_score": 0,
    "experience_score": 0,
    "keywords_score": 0,
    "formatting_score": 0,
    "total": 0
  }},
  "job_description_match_score": {{
    "skill_match": 0,
    "experience_match": 0,
    "keyword_match": 0,
    "overall_match": 0
  }},
  "skills_detected": [],
  "skills_matched": [],
  "skills_missing": [],
  "message": ""
}}

Resume:
{resume}

Job Description:
{jd}
"""


def extract_json(text):
    m = re.search(r"(\{[\s\S]*\})", text)
    if not m:
        raise ValueError("JSON missing")
    return json.loads(m.group(1))


@app.post("/ats", response_model=ATSResponse)
async def ats(req: ATSRequest):
    try:
        prompt = PROMPT.format(resume=req.resume, jd=req.job_description)

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "system", "content": prompt}],
            temperature=0,
            max_tokens=800
        )

        raw = response.choices[0].message.content
        data = extract_json(raw)

        return data

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=10000, reload=True)