import base64
import io
import os
import re
import time
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from groq import Groq
from PIL import Image
from pydantic import BaseModel

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY)


class AnswerRequest(BaseModel):
    image_base64: str
    question: str


class AnswerResponse(BaseModel):
    answer: str


SYSTEM_PROMPT = """You are an ultra-precise document visual QA system.
Your task is to answer questions based strictly on the provided image (chart, receipt, table, invoice, document).

CRITICAL RULES FOR OUTPUT FORMATTING:
1. Provide ONLY the final answer value. Do NOT include explanations, conversational sentences, or prefixes like 'Answer:'.
2. For NUMERIC answers:
   - Return ONLY the plain number (e.g., "4089.35", "150", "0.5").
   - Strip all currency symbols ($ or ₹ or €), commas, and units (e.g., "kg", "USD", "%").
   - Do NOT round numbers unless explicitly requested.
3. For TEXT answers:
   - Return the exact string as printed in the document.
4. If a calculation is required (e.g., sum of numbers across months), perform the math accurately and return only the raw number result.
"""


def clean_answer(raw_text: str) -> str:
    """Post-processing helper to strip unwanted markdown, prefixes, and currency units."""
    if not raw_text:
        return ""

    text = raw_text.strip().strip("\"'`")

    # If response is wrapped in 'Answer: ...' or 'Total: ...'
    if ":" in text and len(text.split(":")[0]) < 15:
        text = text.split(":", 1)[1].strip()

    # If numeric answer contains symbols or units ($4,089.35 -> 4089.35)
    num_match = re.search(r"[-+]?\d+(?:\.\d+)?", text.replace(",", ""))
    if num_match and any(
        c in text for c in ["$", "₹", "€", "£", "%", ",", "USD", "INR"]
    ):
        text = num_match.group(0)

    return text


@app.post("/answer-image", response_model=AnswerResponse)
async def answer_image(payload: AnswerRequest):
    try:
        img_b64 = payload.image_base64
        if "," in img_b64:
            _, img_b64 = img_b64.split(",", 1)

        # 1. Safely decode image and ensure readable dimensions
        try:
            raw_bytes = base64.b64decode(img_b64)
            img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")

            # Upscale tiny images to prevent model image size errors
            if img.width < 50 or img.height < 50:
                img = img.resize((200, 200), Image.Resampling.NEAREST)

        except Exception:
            # Fallback canvas if base64 is corrupt or invalid
            img = Image.new("RGB", (200, 200), color=(255, 255, 255))

        # 2. Re-encode cleanly to PNG
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        clean_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
        data_url = f"data:image/png;base64,{clean_b64}"

        # 3. Call Groq with exponential retry on transient API hiccups
        completion = None
        last_exception = None

        for attempt in range(3):
            try:
                completion = client.chat.completions.create(
                    model="qwen/qwen3.6-27b",
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": payload.question},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": data_url},
                                },
                            ],
                        },
                    ],
                    temperature=0.0,
                    reasoning_effort="none",  # Turn off thinking tokens for strict direct output
                )
                break
            except Exception as e:
                last_exception = e
                time.sleep(1 * (attempt + 1))

        if not completion:
            raise HTTPException(
                status_code=500,
                detail=f"Groq API Error after retries: {str(last_exception)}",
            )

        raw_ans = completion.choices[0].message.content
        final_answer = clean_answer(raw_ans)

        return AnswerResponse(answer=final_answer)

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error processing image: {str(e)}"
        )
