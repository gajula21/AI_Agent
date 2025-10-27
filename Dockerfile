# 1. Start with a official Python image
FROM python:3.10-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Install your SYSTEM dependencies (from your notebook!)
# We update the package list, install ffmpeg/espeak, and clean up
RUN apt-get update -qq && \
    apt-get install -y espeak-ng ffmpeg && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# 4. Copy your requirements file first
COPY requirements.txt .

# 5. Install your Python packages
# --no-cache-dir saves space
RUN pip install --no-cache-dir -r requirements.txt

# 6. Copy ALL your new Python files into the container
COPY . .

# 7. Tell Docker what command to run when the container starts
# This runs your server WITHOUT ngrok (which you don't need in production)
# It uses port 8000, which Lightning.ai will automatically detect
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]