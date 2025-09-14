#!/bin/bash

# Startup script for the FastAPI application
# This script helps with debugging and ensures proper startup

echo "Starting FastAPI RAG Application..."

# Wait for PostgreSQL to be ready
echo "Waiting for PostgreSQL to be ready..."
while ! pg_isready -h postgres -p 5432 -U ${POSTGRES_USER:-rag_user}; do
  echo "PostgreSQL is unavailable - sleeping"
  sleep 2
done

echo "PostgreSQL is ready!"

# Start the FastAPI application
echo "Starting FastAPI server..."
exec uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload
