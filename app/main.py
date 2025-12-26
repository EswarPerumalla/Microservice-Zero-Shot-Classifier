from fastapi import FastAPI, HTTPException, Depends
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import List, Optional
from .classifier import get_classifier

app = FastAPI(
    title="Zero-Shot Text Classification Microservice",
    description="A microservice for classifying text into arbitrary categories without retraining.",
    version="1.0.0"
)

class ClassificationRequest(BaseModel):
    text: str
    labels: List[str]
    multi_label: Optional[bool] = False

class ClassificationResponse(BaseModel):
    sequence: str
    labels: List[str]
    scores: List[float]

@app.get("/", response_class=HTMLResponse)
async def root():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Zero-Shot Text Classification</title>
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&display=swap" rel="stylesheet">
        <style>
            :root {
                --primary: #6366f1;
                --primary-hover: #4f46e5;
                --bg: #f8fafc;
                --card: #ffffff;
                --text: #1e293b;
            }
            body {
                font-family: 'Inter', sans-serif;
                background-color: var(--bg);
                color: var(--text);
                display: flex;
                justify-content: center;
                align-items: center;
                min-height: 100vh;
                margin: 0;
            }
            .container {
                background: var(--card);
                padding: 2rem;
                border-radius: 1rem;
                box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.1);
                width: 100%;
                max-width: 600px;
            }
            h1 { font-weight: 600; margin-bottom: 1.5rem; text-align: center; color: var(--primary); }
            textarea, input {
                width: 100%;
                padding: 0.75rem;
                border: 1px solid #e2e8f0;
                border-radius: 0.5rem;
                margin-bottom: 1rem;
                font-family: inherit;
                box-sizing: border-box;
            }
            button {
                width: 100%;
                padding: 0.75rem;
                background-color: var(--primary);
                color: white;
                border: none;
                border-radius: 0.5rem;
                font-weight: 600;
                cursor: pointer;
                transition: background 0.2s;
            }
            button:hover { background-color: var(--primary-hover); }
            #result {
                margin-top: 1.5rem;
                padding: 1rem;
                border-radius: 0.5rem;
                background: #f1f5f9;
                display: none;
            }
            .score-bar {
                height: 0.5rem;
                background: #e2e8f0;
                border-radius: 1rem;
                margin-bottom: 1rem;
                overflow: hidden;
            }
            .score-fill {
                height: 100%;
                background: var(--primary);
            }
            .label-info { display: flex; justify-content: space-between; margin-bottom: 0.25rem; font-size: 0.875rem; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Zero-Shot Classifier</h1>
            <textarea id="text" rows="4" placeholder="Enter text to classify..."></textarea>
            <input type="text" id="labels" placeholder="Enter labels (comma separated), e.g. sports, politics, cinema">
            <button onclick="classify()">Classify Text</button>
            <div id="result"></div>
        </div>

        <script>
            async function classify() {
                const text = document.getElementById('text').value;
                const labels = document.getElementById('labels').value.split(',').map(l => l.trim());
                const resultDiv = document.getElementById('result');
                
                if (!text || labels.length === 0 || !labels[0]) {
                    alert('Please enter text and labels');
                    return;
                }

                resultDiv.style.display = 'block';
                resultDiv.innerHTML = 'Classifying...';

                try {
                    const response = await fetch('/classify', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ text, labels })
                    });
                    const data = await response.json();
                    
                    resultDiv.innerHTML = '<h3>Results:</h3>';
                    data.labels.forEach((label, i) => {
                        const score = (data.scores[i] * 100).toFixed(2);
                        resultDiv.innerHTML += `
                            <div class="label-info">
                                <span>${label}</span>
                                <span>${score}%</span>
                            </div>
                            <div class="score-bar">
                                <div class="score-fill" style="width: ${score}%"></div>
                            </div>
                        `;
                    });
                } catch (e) {
                    resultDiv.innerHTML = 'Error: ' + e.message;
                }
            }
        </script>
    </body>
    </html>
    """

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

@app.post("/classify", response_model=ClassificationResponse)
async def classify_text(request: ClassificationRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    if not request.labels:
        raise HTTPException(status_code=400, detail="Labels list cannot be empty")
    
    try:
        classifier = get_classifier()
        result = classifier.classify(request.text, request.labels, multi_label=request.multi_label)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
