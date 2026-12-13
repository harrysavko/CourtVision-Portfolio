FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

COPY requirements-etl.txt .
RUN pip install --no-cache-dir -r requirements-etl.txt && python -m pip check

COPY configs/ ./configs/
COPY experiments/ ./experiments/
COPY public_expected_output/ ./public_expected_output/
COPY public_sample/ ./public_sample/
COPY research_results/ ./research_results/
COPY scripts/ ./scripts/
COPY src/ ./src/
COPY tests/ ./tests/

RUN mkdir -p /app/output
CMD ["python", "-m", "src.pipeline"]
