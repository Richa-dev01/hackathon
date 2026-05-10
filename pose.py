from retinaface import RetinaFace
import cv2
import numpy as np

# Load image
img = cv2.imread(r"C:\Users\RICHA\manthanrotated.jpg")

# Detect faces
faces = RetinaFace.detect_faces(img)

# Draw detections
for key in faces.keys():

    identity = faces[key]

    facial_area = identity["facial_area"]

    x1 = int(facial_area[0])
    y1 = int(facial_area[1])
    x2 = int(facial_area[2])
    y2 = int(facial_area[3])

    # Draw face box
    cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)

    # Facial landmarks
    landmarks = identity["landmarks"]

    for point in landmarks.values():

        cv2.circle(
            img,
            (int(point[0]), int(point[1])),
            3,
            (0,0,255),
            -1
        )

# Resize window properly
img = cv2.resize(img, (800,600))

# Show result
cv2.imshow("Face Detection", img)

cv2.waitKey(0)
cv2.destroyAllWindows()