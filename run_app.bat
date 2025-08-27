@echo off
echo Starting RAG Document Q&A System...
echo.
echo Make sure you have:
echo 1. LM Studio running with a model loaded
echo 2. Your vector database ready
echo 3. All dependencies installed (run: pip install -r requirements.txt)
echo.
streamlit run streamlit_rag_app.py
pause
