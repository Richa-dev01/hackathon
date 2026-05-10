from deepface import DeepFace

result = DeepFace.represent(
    img_path=r"C:\Users\RICHA\manthan.jpg.jpg",
    model_name="ArcFace",
    enforce_detection=False
)

embedding = result[0]["embedding"]

print("Embedding length:", len(embedding))
print(embedding)