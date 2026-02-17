# Visual Product Matcher

## Overview
A FastAPI-based application that matches visually similar products using ResNet50 embeddings and cosine similarity.

## Tech Stack
- FastAPI
- PyTorch (ResNet50)
- NumPy
- Scikit-learn

## How It Works
1. Catalog images are converted into embeddings.
2. Uploaded image embedding is compared using cosine similarity.
3. Top 5 similar products are returned.

## Run
uvicorn app.main:app --reload
