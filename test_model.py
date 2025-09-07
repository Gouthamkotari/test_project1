import cv2
import joblib
import numpy as np
import mediapipe as mp

# -------------------------------
# Load trained model
# -------------------------------
MODEL_PATH = "../models/gesture_rf.pkl"
clf = joblib.load(MODEL_PATH)

# Mediapipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(min_detection_confidence=0.7,
                       min_tracking_confidence=0.7)

# -------------------------------
# Start Webcam
# -------------------------------
cap = cv2.VideoCapture(0)
print("🤖 Real-time Gesture Recognition (press 'q' or ESC to quit)")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw landmarks for visualization
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Extract landmarks
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])

            # Predict gesture if correct input length
            if len(landmarks) == clf.n_features_in_:
                X_live = np.array(landmarks).reshape(1, -1)
                probs = clf.predict_proba(X_live)[0]
                pred_idx = np.argmax(probs)
                pred = clf.classes_[pred_idx]
                confidence = probs[pred_idx] * 100

                # Show gesture + accuracy on screen
                cv2.putText(frame, f"{pred} ({confidence:.1f}%)", (50, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3, cv2.LINE_AA)

    cv2.imshow("Gesture Recognition", frame)

    key = cv2.waitKey(1) & 0xFF
    if key in [ord('q'), 27]:  # q or ESC
        break

cap.release()
cv2.destroyAllWindows()
