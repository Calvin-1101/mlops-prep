#---- building the virtual env -----

FROM python:3.14-slim AS builder 
WORKDIR /app 
RUN python -m venv /opt/venv 
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --no-cache-dir --require-hashes -r requirements.txt 

#--- slim runtime ----
FROM python:3.14-slim 
WORKDIR /app 
#create a user called appuser 
RUN useradd --create-home --uid 1000 appuser

COPY --from=builder /opt/venv /opt/venv 
COPY api/ ./api/ 

#from this line onwards, only run the lines based on appuser's adminstrative powers
USER appuser 
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    MLFLOW_TRACKING_URI=http://127.0.0.1:5000 \
    MODEL_URI=models:/california-housing@champion
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]