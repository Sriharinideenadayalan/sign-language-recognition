# Sign Language Recognition Using Deep Learning

## Overview

This project is a real-time Sign Language Recognition system developed using Python, TensorFlow, OpenCV, and MediaPipe. It recognizes hand gestures captured through a webcam and predicts the corresponding sign language alphabet using a trained Convolutional Neural Network (CNN).

## Features

- Real-time hand gesture recognition
- Deep learning model built using TensorFlow/Keras
- Hand landmark detection using MediaPipe
- Image processing with OpenCV
- Model training using the Sign Language MNIST dataset

## Technologies Used

- Python
- TensorFlow / Keras
- OpenCV
- MediaPipe
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Project Structure

```
SL_PROJECT/
│── app.py
│── train_model.py
│── realtime_detection.py
│── sign_language_model.h5
│── sign_mnist_train.csv
│── sign_mnist_test.csv
│── requirements.txt
│── README.md
│── .gitignore
```

## Dataset

This project uses the **Sign Language MNIST** dataset.

Files included:
- `sign_mnist_train.csv`
- `sign_mnist_test.csv`

## How to Run

1. Clone the repository.
2. Install the required libraries:

```bash
pip install -r requirements.txt
```

3. Train the model (optional):

```bash
python train_model.py
```

4. Run real-time sign language recognition:

```bash
python realtime_detection.py
```

## Future Improvements

- Recognize complete words and sentences.
- Improve model accuracy.
- Deploy as a web or mobile application.

## Author

**Sri Harini**