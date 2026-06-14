# 🚗 Vehicle Number Plate Detector

A **Streamlit-based AI web application** that detects and recognizes vehicle number plates from images or video streams using deep learning and computer vision techniques.

## 🔥 Live Demo

👉 Try the app here:  
https://vehiclenumberplatedetector.streamlit.app/

---

## 📌 Project Overview

vehicle_number_plate_detector/
│
├── app1.py # Main Streamlit application
├── utils/
│ ├── detection_utils.py # YOLO detection functions
│ ├── ocr_utils.py # OCR preprocessing + extraction
│
├── cropped_outputs/ # Saved detected plates
├── requirements.txt # Dependencies
└── README.md # Project documentation


---

## 🚀 How It Works

1. Upload a vehicle image  
2. Image is preprocessed using OpenCV  
3. YOLO model detects number plate region  
4. Cropped plate is extracted  
5. EasyOCR reads text from plate  
6. Results are displayed + downloadable  

---

## 🧪 OCR Pipeline

- Image preprocessing (grayscale, filtering)
- Plate region cropping
- Noise reduction
- EasyOCR text recognition



This project uses a trained object detection model (YOLO-based) to detect vehicle number plates and extract relevant information. It is deployed using **Streamlit**, making it easy to use through a simple web interface without any installation.

The system can:
- Detect vehicle number plates from images/videos
- Highlight detected plates with bounding boxes
- Provide real-time inference via web app
- Work directly in browser using Streamlit deployment

---

## ⚙️ Technologies Used

- Python 🐍
- Streamlit 🎈
- OpenCV 👁️
- YOLO (Deep Learning Model)
- NumPy

---

## 🚀 How to Use

1. Open the live application using the link above  
2. Upload an image or video containing a vehicle  
3. Wait for processing  
4. View detected number plate results instantly  

---

## 📷 Features

- ✔️ Real-time number plate detection  
- ✔️ Image upload support  
- ✔️ Video processing support  
- ✔️ Simple and user-friendly UI  
- ✔️ Fast inference using trained model  

---

---

## ⚠️ Limitations

- Accuracy depends on image quality  
- Blur or low-light images reduce performance  
- Extreme angles may affect detection  
- Works best on clear front-facing plates  

---

## 📈 Future Improvements

- 🔥 Improve OCR accuracy with custom-trained model  
- 🚀 Add real-time webcam detection  
- 📊 Store detected plates in database  
- 📱 Mobile optimization  
- 🌍 Multi-language number plate support  

---

## 👨‍💻 Developer

**Noman Khan**  
Computer Vision & AI Enthusiast  

- GitHub: https://github.com/  
- LinkedIn: https://linkedin.com/  

---

## 🌐 Deployment

Deployed using **Streamlit Cloud**

👉 https://vehiclenumberplatedetector.streamlit.app

---

## 📜 License

This project is open-source and available for educational use.

## 📁 Project Structure (Example)
