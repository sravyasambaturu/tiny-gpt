FROM python:3.12-slim
WORKDIR /app
# CPU-only PyTorch keeps the image much smaller
RUN pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir fastapi==0.168.4 uvicorn==0.54.0 pydantic==2.13.5
COPY model.py bigram.py tokenizer.py generate.py app.py ./
COPY runs/gpt ./runs/gpt
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
