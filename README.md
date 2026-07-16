# ✍️ Handwritten Digit Recognition using Deep Learning

A web application built using **TensorFlow**, **Keras**, and **Streamlit** that recognizes handwritten digits (0–9). Users can draw a digit on an interactive canvas, and the trained deep learning model predicts the digit along with its confidence score.

---

## 📌 Project Overview

Handwritten digit recognition is a classic image classification problem in deep learning. This project uses a Convolutional Neural Network (CNN) trained on the **MNIST dataset** to recognize handwritten digits drawn by the user in real time.

The application provides an interactive interface where users can draw digits, visualize the processed image, and view prediction probabilities for all classes.

---

## 🚀 Features

- ✍️ Draw handwritten digits using an interactive canvas
- 🤖 Real-time digit prediction
- 📊 Prediction confidence score
- 📈 Probability distribution chart
- 🖼️ Processed 28×28 image preview
- 🎨 Modern and responsive Streamlit interface
- ⚡ Fast TensorFlow inference

---

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- Streamlit
- OpenCV
- NumPy
- Pandas
- Plotly
- streamlit-drawable-canvas

---

## 📂 Project Structure

```
Handwritten-Digit-Recognition/
│
├── implementation/
│   └── Model training and preprocessing notebook/files
│
├── app.py
│
├── digit_model-1.keras
│
├── requirements.txt
│
└── README.md
```

---

## 📊 Dataset

This project uses the **MNIST Handwritten Digit Dataset**.

- 70,000 grayscale images
- 10 digit classes (0–9)
- Image size: 28 × 28 pixels
- Training Images: 60,000
- Testing Images: 10,000

---

## ⚙️ Installation

### Clone the Repository

```bash
git clone https://github.com/yourusername/Handwritten-Digit-Recognition.git

cd Handwritten-Digit-Recognition
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Application

```bash
streamlit run app.py
```

The application will open automatically in your browser.

---

## 📋 How to Use

1. Launch the application.
2. Draw a handwritten digit (0–9) on the canvas.
3. Click the **Recognize Digit** button.
4. View:
   - Predicted digit
   - Confidence score
   - Top predictions
   - Probability chart
   - Processed image

---

## 🧠 Model Information

- Framework: TensorFlow / Keras
- Model Type: Convolutional Neural Network (CNN)
- Input Shape: 28 × 28 × 1
- Output Classes: 10
- Activation Function: Softmax
- Loss Function: Sparse Categorical Crossentropy
- Optimizer: Adam

---

## 📈 Future Improvements

- Upload handwritten images for prediction
- Dark/Light mode support
- Model comparison dashboard
- Mobile-friendly interface
- Export prediction results
- Drawing history

---


## 👩‍💻 Author

**Sejal Patole**

AI & Machine Learning Enthusiast

---

## ⭐ If you found this project useful, consider giving it a star!