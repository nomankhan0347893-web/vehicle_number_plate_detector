# Vehicle Number Plate Detection

An Automatic Number Plate Recognition (ANPR) application built with Streamlit. It accepts a photograph of a vehicle, locates the number plate, and reads the characters on it with OCR.

Live demo: https://vehiclenumberplatedetector.streamlit.app/

## Description

Number plate recognition is two problems stacked: find the plate, then read it. This application keeps the two stages separate so each can be tuned or replaced independently.

Detection uses a Haar cascade trained on rectangular plate shapes. Recognition uses EasyOCR, a deep-learning OCR library that handles a wide range of fonts and slight skew better than classical template matching. The result is the cropped plate, the extracted text, and a download button.

## How It Works

Images wider than 800 pixels are downscaled first, which bounds detection time on large phone photos without affecting legibility.

The Haar cascade runs on the grayscale image with a scale factor of 1.015 and a minimum neighbour count of 10. The tight scale factor is slow but catches plates at more sizes. Each detection is cropped, outlined in green on the result image, and saved to `cropped_outputs/`.

Before OCR, each crop is upscaled five times with Lanczos interpolation. Small plates are the main cause of OCR failure and upscaling recovers most of them. The upscaled image is converted to grayscale, denoised with non-local means, sharpened with a high-pass kernel, then smoothed with a bilateral filter that preserves edges.

OCR runs with an allowlist of uppercase letters, digits and hyphens, so the model cannot return punctuation or lowercase noise. Detections with a bounding-box area under 5,000 pixels are discarded as likely artefacts. Remaining detections above 0.2 confidence are sorted left to right by x-coordinate and joined. A cleanup step then replaces the digit zero with the letter O and strips most punctuation.

## Results

On clear, front-facing daytime photographs the pipeline locates the plate and returns readable text. Accuracy falls sharply with motion blur, night photography, plates narrower than roughly sixty pixels, and steep viewing angles.

The cascade occasionally fires on radiator grilles or headlight housings. Those produce a crop but no useful text, and the application reports an empty OCR result rather than guessing.

## Tech Stack

- Streamlit for the interface
- OpenCV for detection, cropping and preprocessing
- EasyOCR for character recognition
- PyTorch as EasyOCR's backend
- NumPy for array handling

## Getting Started

Install the dependencies:

```bash
pip install -r requirements.txt
```

The first run downloads EasyOCR's recognition models, which takes a minute or two. They are cached afterwards.

Run the app:

```bash
streamlit run app1.py
```

Open http://localhost:8501.

The interface file is `app1.py`, not `app.py`. The numbered name is a leftover from development when several candidate interfaces existed side by side.

## Project Structure

```
vehicle_number_plate_detector/
├── app1.py                            Streamlit interface
├── utils/
│   ├── detection_utils.py             Cascade detection and cropping
│   ├── ocr_utils.py                   Plate preprocessing and EasyOCR call
│   └── haarcascade_russian_plate_number.xml
├── requirements.txt
├── runtime.txt
├── .gitignore
└── readme.md
```

Only `app1.py`, the two modules under `utils/` and the bundled cascade are used at runtime. There is no training code in this repository: the cascade ships pre-trained, and the detection stage is applied as-is rather than fitted here.

## Configuration

Three settings matter. The cascade's `scaleFactor` controls how finely the detector steps through image scales; lowering it below 1.015 finds more plates at the cost of time. `minNeighbors` controls how many overlapping detections are needed before a region is accepted, and raising it reduces false positives. The OCR confidence threshold of 0.2 in `ocr_utils.py` is deliberately low because EasyOCR is often unsure about a correct read on a blurry plate.

The allowlist in `extract_text_from_plate` restricts output characters. Extend it there if you work with plates that use other glyphs.

## Limitations

The bundled cascade was trained on Russian plates. It generalises reasonably to other rectangular formats but is not tuned for motorcycles, unusual plate proportions, or plates mounted off-centre.

The cleanup step assumes digits should become letters. That suits alphabetic plates but will corrupt a plate whose genuine characters include a zero.

Only still images are accepted. Upload is restricted to JPG, JPEG and PNG.

Plate crops are written to `cropped_outputs/` on the server for every detection. On Streamlit Community Cloud that directory is ephemeral and per-session, so files do not accumulate, but on a long-running local deployment it should be cleaned periodically.

## Author

Noman Khan
GitHub: https://github.com/nomankhan0347893-web

## License

Educational project. No license file is included, so the default copyright applies.
