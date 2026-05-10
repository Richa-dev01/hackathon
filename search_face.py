import faiss
import numpy as np
from deepface import DeepFace

# CCTV image
result = DeepFace.represent(
    img_path=r"C:\Users\RICHA\manthan.jpg.jpg",
    model_name="ArcFace",
    enforce_detection=False
)

embedding = result[0]["embedding"]

# Load database
index = faiss.read_index("suspects.faiss")

# Search
query = np.array([embedding]).astype("float32")

distances, indices = index.search(query, k=3)

print("Distances:", distances)
print("Matched IDs:", indices)

# Threshold check
if distances[0][0] < 25:
    print("MATCH FOUND")
else:
    print("NO MATCH")