# AuroraStay RAG POC

Backend (Flask, port 8000) and frontend (Streamlit, port 8501), each packaged as a Docker image.

## Run in GitHub Codespaces
Add Codespaces secrets `OPENAI_API_KEY` and `OPENAI_API_BASE`, open a Codespace on this repo, then:

```bash
cd backend && docker build -t aurorastay-backend . && \
  docker run -d --network host -e OPENAI_API_KEY -e OPENAI_API_BASE aurorastay-backend
cd ../frontend && docker build -t aurorastay-frontend . && \
  docker run -d --network host aurorastay-frontend
```
Then open the Ports tab, set ports 8000 and 8501 to Public, and open the forwarded 8501 URL.
