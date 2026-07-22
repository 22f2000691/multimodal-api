from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import google.generativeai as genai
import base64

genai.configure(api_key="YOUR_GEMINI_KEY")
model = genai.GenerativeModel("gemini-2.0-flash")

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class Req(BaseModel):
    image_base64: str
    question: str

@app.post("/answer-image")
def answer_image(req: Req):
    img_bytes = base64.b64decode(req.image_base64)
    response = model.generate_content([
        {"mime_type": "image/png", "data": img_bytes},
        f"Answer this question about the image. If the answer is a number, "
        f"reply with ONLY the number, no currency symbols or units. Question: {req.question}"
    ])
    return {"answer": response.text.strip()}