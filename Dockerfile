# NOTE: provided as a starting point; not built/tested in the authoring environment.
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8501 8000
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
# API instead:  docker run -p 8000:8000 <image> uvicorn bikeml.api:app --host 0.0.0.0 --port 8000 --app-dir src
