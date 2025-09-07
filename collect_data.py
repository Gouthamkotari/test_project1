import cv2
import mediapipe as mp
import pandas as pd
import os
import time

# Mediapipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Ensure data folder exists
os.makedirs("../data", exist_ok=True)

# Ask user inputs
gesture_type = input("Enter gesture type (static/dynamic): ").strip().lower()
gesture_name = input("Enter gesture name: ").strip()
num_samples = int(input("Enter number of samples to collect: "))

cap = cv2.VideoCapture(0)
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)

data = []
start_time = time.time()
collected = 0

print(f"Collecting {gesture_type} gesture: {gesture_name}.")
print(f"Target: {num_samples} samples. Press 'q' to stop early.")

while cap.isOpened() and collected < num_samples:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Extract landmarks
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
            
            if gesture_type == "static":
                data.append(landmarks + [gesture_name])
            else:
                timestamp = time.time() - start_time
                data.append([timestamp] + landmarks + [gesture_name])
            
            collected += 1

    # Show progress on screen
    cv2.putText(frame, f"Collected: {collected}/{num_samples}", 
                (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Collecting Data", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Save CSV
df = pd.DataFrame(data)
if gesture_type == "static":
    df.to_csv(f"../data/static_{gesture_name}.csv", index=False)
else:
    df.to_csv(f"../data/dynamic_{gesture_name}.csv", index=False)

print(f"✅ Data saved! Collected {collected} samples.")
