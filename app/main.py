import os
import numpy as np
from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
import shutil

from app.embedding import get_embedding
from app.similarity import find_similar_products

app = FastAPI()

CATALOG_FOLDER = "data/catalog"
EMBEDDING_FILE = "embeddings/catalog_embeddings.npy"

# Mount static folder
app.mount("/static", StaticFiles(directory="static"), name="static")


app.mount("/data", StaticFiles(directory="data"), name="data")


def generate_catalog_embeddings():
    embeddings = []
    image_files = []

    for filename in os.listdir(CATALOG_FOLDER):
        path = os.path.join(CATALOG_FOLDER, filename)
        embedding = get_embedding(path)
        embeddings.append(embedding)
        image_files.append(filename)

    np.save(EMBEDDING_FILE, np.array(embeddings))
    np.save("embeddings/image_names.npy", np.array(image_files))


if not os.path.exists(EMBEDDING_FILE):
    print("Generating catalog embeddings...")
    generate_catalog_embeddings()

catalog_embeddings = np.load(EMBEDDING_FILE)
image_names = np.load("embeddings/image_names.npy")


@app.get("/", response_class=HTMLResponse)
def home():
    with open("static/index.html") as f:
        return f.read()


@app.post("/match")
async def match_product(file: UploadFile = File(...)):
    upload_path = f"temp_{file.filename}"

    with open(upload_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    query_embedding = get_embedding(upload_path)

    indices, scores = find_similar_products(
        query_embedding,
        catalog_embeddings
    )

    results = []
    for idx, score in zip(indices, scores):
        results.append({
            "image": image_names[idx],
            "similarity": float(score)
        })

    os.remove(upload_path)

    return {"matches": results}
