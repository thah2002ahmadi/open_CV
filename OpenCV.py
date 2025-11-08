# face_detection.py

import cv2

def detect_faces(image_path):
    # بارگذاری مدل آماده‌ی تشخیص چهره
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    # خواندن تصویر
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # شناسایی چهره‌ها
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    print(f"👀 تعداد چهره‌های شناسایی‌شده: {len(faces)}")

    # رسم مستطیل دور چهره‌ها
    for (x, y, w, h) in faces:
        cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)

    # نمایش نتیجه
    cv2.imshow("Face Detection", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def main():
    print("📸 سیستم تشخیص چهره با OpenCV")
    path = input("مسیر تصویر را وارد کن: ")
    detect_faces(path)

if __name__ == "__main__":
    main()
