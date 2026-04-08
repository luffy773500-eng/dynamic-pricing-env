FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install dependencies first for layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all project files
COPY . .

# Set Python path so module imports work
ENV PYTHONPATH=/app

# Expose HuggingFace standard port
EXPOSE 7860

# Health check
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/health')" || exit 1

# Run the Gradio app (HuggingFace Spaces compatible)
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "7860"]
