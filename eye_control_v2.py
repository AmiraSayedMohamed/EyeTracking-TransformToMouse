import cv2
import mediapipe as mp
import pyautogui
import time

time.sleep(3)
cam = cv2.VideoCapture(0)
face_mesh = mp.solutions.face_mesh.FaceMesh(refine_landmarks=True)
screen_w, screen_h = pyautogui.size()

# متغير لمنع الضغط المتكرر
has_blinked = False

while True:
    _, frame = cam.read()
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    output = face_mesh.process(rgb_frame)
    landmark_points = output.multi_face_landmarks
    frame_h, frame_w, _ = frame.shape

    if landmark_points:
        landmarks = landmark_points[0].landmark

        # ----- تحريك الماوس (نفس الكود القديم) -----
        for id, landmark in enumerate(landmarks[474:478]):
            x = int(landmark.x * frame_w)
            y = int(landmark.y * frame_h)
            cv2.circle(frame, (x, y), 3, (0, 255, 0))
            if id == 1:
                screen_x = screen_w / frame_w * x
                screen_y = screen_h / frame_h * y
                pyautogui.moveTo(screen_x, screen_y)

        # ----- كشف الرمشة باستخدام EAR -----
        p1 = landmarks[33]
        p2 = landmarks[158]
        p3 = landmarks[159]
        p4 = landmarks[133]
        p5 = landmarks[145]
        p6 = landmarks[153]

        # حساب المسافات
        vertical1 = ((p2.x - p5.x) ** 2 + (p2.y - p5.y) ** 2) ** 0.5
        vertical2 = ((p3.x - p6.x) ** 2 + (p3.y - p6.y) ** 2) ** 0.5
        horizontal = ((p1.x - p4.x) ** 2 + (p1.y - p4.y) ** 2) ** 0.5

        # حساب نسبة EAR
        if horizontal > 0:  # منع القسمة على صفر
            ear = (vertical1 + vertical2) / (2.0 * horizontal)
        else:
            ear = 0

        # رسم النقاط (عشان تشوفيها بنفسجية)
        for point in [p1, p2, p3, p4, p5, p6]:
            x = int(point.x * frame_w)
            y = int(point.y * frame_h)
            cv2.circle(frame, (x, y), 2, (0, 255, 255))

        # عرض قيمة EAR على الشاشة عشان تظبطي العتبة بسهولة
        cv2.putText(frame, f"EAR: {ear:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        # الضغط عند الرمشة (جربي تظبطي الرقم 0.2 حسب ما يناسبك)
        if ear < 0.2 and not has_blinked:
            pyautogui.click()
            print("👆 Done Press")
            has_blinked = True
        elif ear >= 0.2:
            has_blinked = False

    cv2.imshow('Eye Controlled Mouse', frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cam.release()
cv2.destroyAllWindows()
