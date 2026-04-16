import uvicorn
from dotenv import load_dotenv
load_dotenv()
from pydantic import BaseModel
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from agents import process_fraud_claim

app = FastAPI(title="Rider Backend API")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # allow all for development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {"message": "Welcome to the Rider FastAPI server!"}

@app.get("/health")
async def health_check():
    return {"status": "ok"}

class ClaimInput(BaseModel):
    location: str
    description: str

@app.post("/fraud-detect")
async def detect_fraud(claim: ClaimInput):
    try:
        # call the master agent
        result = process_fraud_claim(claim.location, claim.description)
        return result
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
