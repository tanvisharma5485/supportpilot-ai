FROM python:3.11-slim

WORKDIR /code

# Copy project dependencies
COPY requirements.txt .

# Install CPU-only PyTorch
RUN python -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Install remaining dependencies
RUN python -m pip install --no-cache-dir -r requirements.txt

# Copy the application, including the RAG folder
COPY app ./app

# Expose FastAPI port
EXPOSE 8000

# Start FastAPI
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]