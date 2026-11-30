#!/bin/sh
# Container start-up: bring the database schema up to date, then start the API.
# If a command is given (e.g. `docker compose run --rm backend pytest`), run that instead.
set -e

if [ "$#" -gt 0 ]; then
  exec "$@"
fi

echo "Applying database migrations..."
alembic upgrade head

echo "Starting API server..."
exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --log-level "${LOG_LEVEL:-info}"
