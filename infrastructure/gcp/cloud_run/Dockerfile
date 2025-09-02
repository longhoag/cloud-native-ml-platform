FROM python:3.9-slim

WORKDIR /app

# Install Poetry
RUN pip install poetry

# Copy Poetry configuration
COPY pyproject.toml poetry.lock* ./

# Configure Poetry to not create virtual environment
RUN poetry config virtualenvs.create false

# Install dependencies
RUN poetry install --no-dev

# Copy source code
COPY src/ ./src/
COPY config/ ./config/

EXPOSE 8000

CMD ["poetry", "run", "uvicorn", "src.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]
