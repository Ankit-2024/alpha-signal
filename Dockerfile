# 1. Use the official, lightweight Python 3.12 image to match your local setup
FROM python:3.12-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Install system tools (required for compiling heavy ML libraries like PyTorch)
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 4. Copy ONLY the requirements first (this makes future rebuilds lightning fast)
COPY requirements.txt .

# 5. Install the Python packages
RUN pip install --no-cache-dir -r requirements.txt

# 6. Copy the rest of your actual code into the container
COPY . .

# 7. Expose the port Streamlit uses
EXPOSE 8501

# 8. Tell the container how to run the app
CMD ["streamlit", "run", "src/dashboard.py", "--server.port=8501", "--server.address=0.0.0.0"]