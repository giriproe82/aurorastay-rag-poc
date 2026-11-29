#!/bin/bash
cd /workspaces/aurorastay-rag-poc/backend && nohup gunicorn -b 0.0.0.0:8000 --workers 1 --timeout 180 app:app > /tmp/backend.log 2>&1 &
cd /workspaces/aurorastay-rag-poc/frontend && nohup streamlit run app.py --server.port=8501 --server.address=0.0.0.0 --server.headless true > /tmp/frontend.log 2>&1 &
