FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml README.md ./
RUN pip install --no-cache-dir .

COPY src ./src

EXPOSE 8765

ENV LISTEN_HOST=0.0.0.0
ENV LISTEN_PORT=8765

CMD ["nim-smart-proxy"]
