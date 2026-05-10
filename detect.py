from retinaface import RetinaFace
import cv2

# Load image
img = cv2.imread(r"C:\Users\RICHA\manthan.jpg.jpg")

# Detect faces
faces = RetinaFace.detect_faces(img)

print(faces)

# Draw face boxes
for key in faces.keys():

    identity = faces[key]

    facial_area = identity["facial_area"]

    x1 = int(facial_area[0])
    y1 = int(facial_area[1])
    x2 = int(facial_area[2])
    y2 = int(facial_area[3])

    # Draw rectangle
    cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)

# Resize image for proper display
img = cv2.resize(img, (800, 600))

# Show image
cv2.imshow("Face Detection", img)

cv2.waitKey(0)
cv2.destroyAllWindows()