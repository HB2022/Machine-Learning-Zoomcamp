# Homework 10: Kubernetes and Model Serving - Submission Notes

This document outlines the exact steps taken to complete Homework 10 using WSL2 (Ubuntu) with native Docker Engine, after encountering memory limitations with Docker Desktop on Windows.

## Prerequisites & Setup
*   Moved from Docker Desktop to **WSL2 + native Docker Engine** to resolve memory issues.
*   Installed `kind` (v0.33.0) and `kubectl` (v1.37.4) directly into the WSL environment.
*   Organized the project structure into: `cohorts/2026/homework/` containing both `05-deployment` and `10-kubernetes` folders to match the homework's expected paths.

## Question 1 — Local container schema
*   Built the image inside WSL2: `docker build -t zoomcamp-model:2026-hw10 .` (Took 4589.9s due to network throttling).
*   Ran the container in the background: `docker run -d --name hw10-api -p 9696:9696 zoomcamp-model:2026-hw10`
*   Tested the API: `docker exec -it hw10-api python q6_test.py`
*   **Output:** `{'conversion_probability': 0.769799, 'conversion': True}`
*   **Answer:** **0.770**

## Question 2 — Environment check
*   `kind version` -> `0.33.0`
*   `kubectl version --client` -> `v1.37.4`
*(Note: Recorded for notes, not a graded multiple-choice answer).*

## Question 3 — Kubernetes primitives
*   **Answer:** **Pod**
*(The Pod is the smallest deployable computing unit that Kubernetes creates and manages).*

## Question 4 — Default service type
*   Created the cluster: `kind create cluster --name mlzoomcamp-2026`
*   Ran: `kubectl get services --context kind-mlzoomcamp-2026`
*   **Answer:** **ClusterIP**

## Question 5 — Load the local image
*   Loaded the image into the cluster: `kind load docker-image zoomcamp-model:2026-hw10 --name mlzoomcamp-2026`
*   **Answer:** **kind load docker-image**

## Question 6 — Deploy the API
*   Applied the deployment: `kubectl apply -f deployment.yaml --context kind-mlzoomcamp-2026`
*   Verified the Pod was running: `kubectl get pods --context kind-mlzoomcamp-2026`
*   **Answer:** **9696**

## Question 7 — Expose the deployment
*   Applied the service: `kubectl apply -f service.yaml --context kind-mlzoomcamp-2026`
*   Started port forwarding: `kubectl port-forward service/subscription 9696:80 --context kind-mlzoomcamp-2026`
*   Ran the test from a second terminal using Python: `python3 ../05-deployment/q6_test.py`
*   **Output:** `{'conversion_probability': 0.769799, 'conversion': True}`
*   **Answer:** **app: subscription**

## Question 8 — HPA configuration
*   Applied the HPA: `kubectl apply -f hpa.yaml --context kind-mlzoomcamp-2026`
*   Checked the HPA: `kubectl get hpa subscription-hpa --context kind-mlzoomcamp-2026`
*   Output showed `cpu: <unknown>/20%` (expected, as metrics-server is not installed).
*   **Answer:** **3**

## Clean up
*   Stopped port-forwarding (Ctrl+C).
*   Deleted the cluster: `kind delete cluster --name mlzoomcamp-2026`
*   Stopped local container: `docker stop hw10-api`
