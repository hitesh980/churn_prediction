FROM python:3.10-slim


WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt


COPY predict.py .
COPY final_best_model.bin .
COPY model_features.pkl .

EXPOSE 9696


ENTRYPOINT ["gunicorn", "--bind=0.0.0.0:9696", "predict:app"]