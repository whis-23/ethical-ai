# Step 1: Use an official Python base image
# Using Python 3.9 for compatibility with modern SonarQube scanners
FROM python:3.9-slim

# Step 2: Identification Metadata (Task 1 & 2 Requirement)
# This labels the image with your specific roll numbers
LABEL maintainer="22F-3722, 22F-3708"
LABEL project="Ethical AI"

# Step 3: Set Environment Variables
# These will show up when you run 'docker inspect'
ENV STUDENT_ROLL_1="22F-3722"
ENV STUDENT_ROLL_2="22F-3708"
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Step 4: Set the working directory inside the container
WORKDIR /app

# Step 5: Install system dependencies
# Needed for some statistical libraries and general maintenance
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Step 6: Install Python dependencies
# This assumes the repo has a requirements.txt file
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Step 7: Copy the project source code into the container
COPY . .

# Step 8: Execution Command
# We run a simple version check or the validator itself to prove it runs
# This will be your "docker run" screenshot evidence
CMD ["python", "-c", "print('Project: Ethical AI'); print('Students: 22F-3722 & 22F-3708'); import sys; print('Python Version:', sys.version)"]