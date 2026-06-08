FROM python:3.13-slim

WORKDIR /workspace

COPY requirements.txt pyproject.toml README.md .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
RUN pip install --no-cache-dir --no-deps .

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
