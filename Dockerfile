# Slim Python base; dependency layer is cached because requirements.txt is copied and installed before the code.
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONPATH=/app PYTHONUNBUFFERED=1

COPY requirements.txt .
# --extra-index-url selects the CPU build of PyTorch (the default PyPI wheel on Linux pulls in multi-gigabyte CUDA libraries).
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY . .

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
