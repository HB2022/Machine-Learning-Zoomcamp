FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir --timeout 300 --retries 5 -r requirements.txt

COPY . .

EXPOSE 9696

CMD ["gunicorn", "-b", "0.0.0.0:9696", "predict:app"]