#!/bin/bash
set -a
source .env
set +a

export API_URL="http://localhost:${HOST_API_PORT:-8000}"

echo "API_URL=$API_URL"
