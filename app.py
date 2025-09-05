from flask import Flask, render_template, request, redirect, url_for
import cv2
import numpy as np
import os

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads/'

def face_swap(img1_path, img2_path, output_path):
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)

    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces1 = detector.detectMultiScale(gray1, 1.3, 5)
    faces2 = detector.detectMultiScale(gray2, 1.3, 5)

    if len(faces1) == 0 or len(faces2) == 0:
        return False

    x, y, w, h = faces1[0]
    face1 = img1[y:y+h, x:x+w]

    x2, y2, w2, h2 = faces2[0]
    img2[y2:y2+h2, x2:x2+w2] = cv2.resize(face1, (w2, h2))

    cv2.imwrite(output_path, img2)
    return True

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file1 = request.files['file1']
        file2 = request.files['file2']

        path1 = os.path.join(app.config['UPLOAD_FOLDER'], file1.filename)
        path2 = os.path.join(app.config['UPLOAD_FOLDER'], file2.filename)
        output = os.path.join(app.config['UPLOAD_FOLDER'], "output.jpg")

        file1.save(path1)
        file2.save(path2)

        if face_swap(path1, path2, output):
            return render_template("index.html", result=output)
        else:
            return render_template("index.html", error="No face detected!")
    return render_template("index.html")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
