# Vehicle Number Plate Detection

Finds candidate number plates in a vehicle photo and reads their text. The interface displays the image, detection boxes, plate crops, and OCR results.

## Live Demo

[Open the demo listed on the portfolio](https://vehiclenumberplatedetector.streamlit.app/).

## Tech Stack

Python 3.11, Streamlit, OpenCV, EasyOCR, PyTorch, NumPy, and Pillow.

## Getting Started

```bash
git clone https://github.com/nomankhan0347893-web/vehicle_number_plate_detector.git
cd vehicle_number_plate_detector
python -m pip install -r requirements.txt
python -m streamlit run app1.py
```

Open [http://localhost:8501](http://localhost:8501).

## Environment Variables

No project-specific environment variables are required for the documented local workflow.

## Processing and Limitations

The app uses the bundled Haar cascade to find candidate plates, then applies EasyOCR in CPU mode. EasyOCR may download language/model files the first time it runs. The working directory needs to be writable because detections save plate crops under `croped_outputs/`.

Use only images you are allowed to process. Clear, front-facing plates work best. The OCR cleanup can change ambiguous characters, including zero and the letter O; manually verify results.

## License

No repository-level license was found. Check the bundled cascade and dependency terms separately.
