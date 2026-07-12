# Step 1: Use an official lightweight Python image
FROM python:3.11-slim

# Step 2: Set the working directory inside the container
WORKDIR /app

# Step 3: Copy the dependencies list and install them
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Step 4: Copy your Python script and knowledge file into the container
COPY rag.py .
COPY knowledge.txt .

# Step 5: Run the script when the container starts
CMD ["python", "rag.py"]