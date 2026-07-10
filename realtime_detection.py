import cv2
import numpy as np
import mediapipe as mp
import time
import difflib
import os
from tensorflow.keras.models import load_model

# =========================
# LOAD MODEL
# =========================
model = load_model("sign_language_model.h5")

labels = [
    'A','B','C','D','E','F','G','H','I',
    'K','L','M','N','O','P','Q','R','S',
    'T','U','V','W','X','Y'
]

# =========================
# AUTOCORRECT DICTIONARY
# =========================
DICTIONARY = [
    "HELLO",
    "THANKS",
    "PLEASE",
    "YES",
    "NO",
    "GOOD",
    "BAD",
    "LOVE",
    "HELP",
    "STOP",
    "CAT",
    "DOG"
]

def autocorrect(word):
    if len(word) > 2:
        matches = difflib.get_close_matches(
            word,
            DICTIONARY,
            n=1,
            cutoff=0.6
        )
        if matches:
            return matches[0]
    return word

# =========================
# VOICE FUNCTION
# =========================
def speak(text):
    os.system(f'say "{text}"')

# =========================
# MEDIAPIPE HANDS
# =========================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

# =========================
# CAMERA
# =========================
cap = cv2.VideoCapture(0)

word = ""
last_letter = ""
stable_count = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    predicted_letter = ""

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            h, w, c = frame.shape

            x_list = []
            y_list = []

            for lm in hand_landmarks.landmark:
                x_list.append(int(lm.x * w))
                y_list.append(int(lm.y * h))

            x_min = max(min(x_list) - 20, 0)
            y_min = max(min(y_list) - 20, 0)
            x_max = min(max(x_list) + 20, w)
            y_max = min(max(y_list) + 20, h)

            hand_img = frame[y_min:y_max, x_min:x_max]

            if hand_img.size != 0:
                gray = cv2.cvtColor(
                    hand_img,
                    cv2.COLOR_BGR2GRAY
                )

                resized = cv2.resize(
                    gray,
                    (28, 28)
                )

                normalized = resized / 255.0

                reshaped = normalized.reshape(
                    1, 28, 28, 1
                )

                prediction = model.predict(
                    reshaped,
                    verbose=0
                )

                class_index = np.argmax(
                    prediction
                )

                confidence = np.max(
                    prediction
                )

                predicted_letter = labels[
                    class_index
                ]

                # Stable prediction
                if confidence > 0.75:
                    if predicted_letter == last_letter:
                        stable_count += 1
                    else:
                        stable_count = 0

                    if (
                        stable_count >= 12
                        and (
                            len(word) == 0
                            or word[-1]
                            != predicted_letter
                        )
                    ):
                        word += predicted_letter
                        stable_count = 0
                        time.sleep(0.5)

                    last_letter = predicted_letter

                # Draw box
                cv2.rectangle(
                    frame,
                    (x_min, y_min),
                    (x_max, y_max),
                    (255, 0, 255),
                    2
                )

    # Correct word
    corrected_word = autocorrect(word)

    # =========================
    # DISPLAY TEXT
    # =========================
    cv2.putText(
        frame,
        "Vision-Based Sign Language Translator",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "Letter: " + predicted_letter,
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "Raw: " + word,
        (20, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2
    )

    cv2.putText(
        frame,
        "Corrected: " + corrected_word,
        (20, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        "Press S=Speak  C=Clear  Q=Quit",
        (20, 190),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (200, 200, 200),
        2
    )

    cv2.imshow(
        "Vision-Based Sign Language Translator",
        frame
    )

    # =========================
    # KEYBOARD
    # =========================
    key = cv2.waitKey(1) & 0xFF

    if key == ord('s'):
        if corrected_word != "":
            speak(corrected_word)

    elif key == ord('c'):
        word = ""

    elif key == ord('q'):
        break

# =========================
# CLOSE
# =========================
cap.release()
cv2.destroyAllWindows()