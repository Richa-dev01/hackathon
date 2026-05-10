import faiss
import numpy as np
from deepface import DeepFace

# List of suspect images
suspect_images = [
    r"C:\Users\RICHA\manthan.jpg.jpg",
    r"C:\Users\RICHA\manthanrotated.jpg",
    r"C:\Users\RICHA\manthanp.jpg"
]

embeddings = []

for img in suspect_images:
    result = DeepFace.represent(
        img_path=img,
        model_name="ArcFace",
        enforce_detection=False
    )

    embedding = result[0]["embedding"]
    embeddings.append(embedding)

# Convert to numpy array
embeddings = np.array(embeddings).astype("float32")

# Create FAISS index
dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

# Add embeddings
index.add(embeddings)

# Save database
faiss.write_index(index, "suspects.faiss")

print("Database created successfully!")