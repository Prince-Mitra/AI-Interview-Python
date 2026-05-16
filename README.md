# AI Interview — Python Service

## Local development

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Open http://localhost:8000/docs to test all endpoints.

## Deploy to Railway (recommended)

1. Push this folder to GitHub
2. Go to railway.app → New Project → Deploy from GitHub repo
3. Select your repo
4. Railway auto-detects Dockerfile — no config needed
5. In Railway dashboard → Variables tab → add:
   - ALLOWED_ORIGINS = https://your-frontend.vercel.app
6. Click Deploy → copy the public URL shown in the dashboard
   e.g. https://ai-interview-python-production.up.railway.app
7. Paste that URL into the Node backend PYTHON_SERVICE_URL variable

## API endpoints

POST /generate-questions   — get random questions
POST /evaluate-answer      — score an answer
POST /final-analysis       — session summary
GET  /health               — health check
