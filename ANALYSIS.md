# Ethical AI Validator - Static Analysis & Dockerization

## 👥 Group Information

* **Muhammad Abdullah** - Roll No: 22F-3722
* **Syed Muhammad Taqi** - Roll No: 22F-3708

## 📝 Project Overview

This repository contains a forked version of the **Ethical AI Validator**. The project is a Python-based tool designed to detect bias and assess fairness in AI models through statistical parity analysis and GDPR/AI Act compliance reporting.

As part of our Software Quality Assurance assignment, we have:

1. Containerized the application using Docker.
2. Deployed a local SonarQube server using Docker containers.
3. Performed static code analysis to identify and interpret code smells and maintainability issues.

---

## 🚀 Task 2: Docker Execution Steps

We have provided a custom `Dockerfile` to ensure a consistent environment for the validator.

### 1. Build the Docker Image

From the project root directory, run the following command to build the image:

```bash
docker build -t ethical-ai-project .

```

### 2. Run the Container

Execute the container to verify the environment setup:

```bash
docker run --name ethical_analysis_container ethical-ai-project

```

*Note: The output will explicitly display the project name and our student roll numbers (22F-3722 & 22F-3708).*

---

## 🔍 Task 3 & 4: SonarQube Analysis Steps

Follow these steps to replicate the static analysis results.

### 1. Setup SonarQube Environment

Create a dedicated Docker network and launch the SonarQube community server:

```bash
# Create network
docker network create sonarqube-net

# Run SonarQube container
docker run -d --name sonarqube --network sonarqube-net -p 9000:9000 sonarqube:community

```

### 2. Access the Dashboard

* Navigate to `http://localhost:9000` in your browser.
* Log in with default credentials (`admin`/`admin`) and create a new manual project named **Ethical-AI-Validator**.

### 3. Execute the Static Scan

Run the SonarScanner via Docker. Ensure you replace `PASTE_YOUR_TOKEN` with the specific token generated from your SonarQube dashboard:

```bash
docker run --rm \
    --network sonarqube-net \
    -v "$(pwd):/usr/src" \
    sonarsource/sonar-scanner-cli \
    -Dsonar.projectKey=Ethical-AI-Validator \
    -Dsonar.sources=. \
    -Dsonar.host.url=http://sonarqube:9000 \
    -Dsonar.login=PASTE_YOUR_TOKEN

```

---

## 📊 Analysis Summary

Our analysis of the `main` branch yielded the following metrics:

* **Quality Gate:** PASSED
* **Code Smells:** 95
* **Reliability Issues:** 15
* **Maintainability Rating:** A
* **Security Hotspots:** 2

