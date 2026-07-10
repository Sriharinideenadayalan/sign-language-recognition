import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import mediapipe as mp
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
import av

# Load model
model = load_model("sign_language_model.h5")

labels = [
    'A','B','C','D','E','F','G','H','I',
    'K','L','M','N','O','P','Q','R','S',
    'T','U','V','W','X','Y'
]

# Mediapipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# Word variables
word = ""
last_letter = ""
stable_count = 0

st.title("🖐️ Sign Language to Text (Web App)")

class SignLanguageTransformer(VideoTransformerBase):

    def __init__(self):
        self.word = ""
        self.last_letter = ""
        self.stable_count = 0

    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:

                h, w, c = img.shape

                x_list = []
                y_list = []

                for lm in hand_landmarks.landmark:
                    x_list.append(int(lm.x * w))
                    y_list.append(int(lm.y * h))

                x_min, x_max = min(x_list), max(x_list)
                y_min, y_max = min(y_list), max(y_list)

                padding = 20
                x_min -= padding
                y_min -= padding
                x_max += padding
                y_max += padding

                hand_img = img[y_min:y_max, x_min:x_max]

                if hand_img.size != 0:
                    gray = cv2.cvtColor(hand_img, cv2.COLOR_BGR2GRAY)
                    resized = cv2.resize(gray, (28,28))
                    normalized = resized / 255.0
                    reshaped = normalized.reshape(1,28,28,1)

                    prediction = model.predict(reshaped, verbose=0)
                    class_index = np.argmax(prediction)
                    predicted_letter = labels[class_index]
                    confidence = np.max(prediction)

                    if confidence > 0.6:
                        if predicted_letter == self.last_letter:
                            self.stable_count += 1
                        else:
                            self.stable_count = 0

                        if self.stable_count == 8 and (len(self.word) == 0 or self.word[-1] != predicted_letter):
                            self.word += predicted_letter
                            self.stable_count = 0

                    self.last_letter = predicted_letter

                    cv2.putText(img, "Letter: " + predicted_letter,
                                (50,50), cv2.FONT_HERSHEY_SIMPLEX,
                                1, (0,255,0), 2)

                    cv2.putText(img, "Word: " + self.word,
                                (50,100), cv2.FONT_HERSHEY_SIMPLEX,
                                1, (0,0,255), 2)

                    cv2.rectangle(img, (x_min,y_min), (x_max,y_max), (255,0,0), 2)

                mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        return img

webrtc_streamer(
    key="sign-language",
    video_transformer_factory=SignLanguageTransformer
)