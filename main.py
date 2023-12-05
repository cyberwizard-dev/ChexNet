from fastapi import FastAPI, File, UploadFile, HTTPException
import torch
import os
from contextlib import asynccontextmanager
from model import ChexNet
from utils import process_image, CLASS_NAMES

MODEL_PATH = "chexnet_weights.pth"

model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    model = ChexNet()
    if os.path.exists(MODEL_PATH):
        model.load_weights(MODEL_PATH)
    else:
        print(f"Warning: Model weights not found at {MODEL_PATH}. Using random/ImageNet weights.")
    model.eval()
    yield

app = FastAPI(title="ChexNet API", lifespan=lifespan)

@app.get("/")
def home():
    return {"message": "ChexNet API is running. use POST /predict to analyze chest X-rays."}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")
    
    try:
        contents = await file.read()
        input_tensor = process_image(contents)
        
        with torch.no_grad():
            output = model(input_tensor)
            
        probabilities = output[0].tolist()
        results = {name: round(prob, 4) for name, prob in zip(CLASS_NAMES, probabilities)}
        sorted_results = dict(sorted(results.items(), key=lambda item: item[1], reverse=True))
        
        return {"filename": file.filename, "predictions": sorted_results}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
