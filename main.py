import os
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from groq import Groq
from pydantic import BaseModel, Field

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


class InvoiceRequest(BaseModel):
    invoice_text: str


class InvoiceResponse(BaseModel):
    invoice_no: Optional[str] = Field(
        default=None,
        description="The invoice/reference number. Null if missing.",
    )
    date: Optional[str] = Field(
        default=None,
        description="Date in ISO format YYYY-MM-DD. Null if missing.",
    )
    vendor: Optional[str] = Field(
        default=None,
        description="Name of the selling vendor/company. Null if missing.",
    )
    amount: Optional[float] = Field(
        default=None,
        description="Subtotal amount BEFORE tax as a number/float (e.g., 2199.00). Null if missing.",
    )
    tax: Optional[float] = Field(
        default=None,
        description="Tax amount ONLY as a number/float (e.g., 395.82). Null if missing.",
    )
    currency: Optional[str] = Field(
        default=None,
        description="3-letter currency code (e.g., INR, USD, EUR). Null if missing.",
    )


# Word 'JSON' included explicitly to satisfy Groq requirement
SYSTEM_PROMPT = """You are a precision invoice extraction parser. Output your response as a valid JSON object matching the requested schema.

Extract the following structured fields from the raw invoice text:
1. "invoice_no": The primary invoice or reference number (string).
2. "date": Invoice date converted to ISO format YYYY-MM-DD (string).
3. "vendor": Vendor or issuer business name (string).
4. "amount": The SUBTOTAL amount BEFORE tax as a plain float number (no commas, no currency symbols).
5. "tax": The TAX amount ONLY (GST, IGST, VAT, Sales Tax) as a plain float number (no commas, no currency symbols).
6. "currency": 3-letter currency code (e.g. INR, USD, EUR). Infer from symbols like 'Rs.' -> 'INR', '$' -> 'USD', '€' -> 'EUR' if not explicitly stated.

Rules:
- You must always return all 6 JSON keys.
- If a field is missing or cannot be found, use null.
"""


@app.post("/extract", response_model=InvoiceResponse)
async def extract_invoice(payload: InvoiceRequest):
    try:
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Extract fields from this invoice text and output JSON:\n\n{payload.invoice_text}",
                },
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
        )

        raw_json = completion.choices[0].message.content
        result = InvoiceResponse.model_validate_json(raw_json)
        return result

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error parsing invoice text: {str(e)}"
        )
