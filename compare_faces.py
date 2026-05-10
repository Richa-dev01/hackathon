from deepface import DeepFace

result = DeepFace.verify(
    img1_path=r"C:\Users\RICHA\manthan.jpg.jpg",
    img2_path=r"C:\Users\RICHA\manthanrotated.jpg",
    model_name="ArcFace",
    enforce_detection=False
)

print(result)