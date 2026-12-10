FROM python:3.12.7-slim

WORKDIR /app

COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY src/ src/
COPY models/ models/

ENV PYTHONUNBUFFERED=1
EXPOSE 8000

CMD ["gunicorn", "--pythonpath", "src", "-w", "4", "-b", "0.0.0.0:8000", "app:app"]