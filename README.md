# Melanoma Detection System

A deep learning-based web application for automated melanoma skin lesion detection and classification using ensemble learning with multiple CNN architectures.

## 📋 Overview

This project implements a multi-model classification system to detect melanoma from skin lesion images. It combines predictions from four different pre-trained convolutional neural networks (CNNs) and provides visual explanations through gradient-based saliency maps to highlight which image regions influenced each model's decision.

## ✨ Features

- **Multi-Model Ensemble**: Combines predictions from DenseNet121, MobileNetV2, ResNet50, and NASNetMobile
- **Automated Preprocessing**:
  - Hair removal via morphological operations and inpainting
  - Color normalization using CLAHE (Contrast Limited Adaptive Histogram Equalization)
  - Standardized image resizing to 224×224 pixels
- **Saliency Maps**: Visual explanations showing which image regions the models focus on during prediction
- **Performance Metrics**: Real-time latency measurement for each model inference
- **Web Interface**: Flask-based user-friendly web application for image upload and prediction
- **Integration Testing**: Comprehensive test suite to validate the complete pipeline

## 📁 Project Structure

```
Melanoma detection/
├── app.py                          # Flask web application
├── models_loader.py                # Model loading and prediction pipeline
├── test_app.py                     # Integration test suite
├── preprocessing-cv (2).ipynb       # Data preprocessing notebook
├── models/                         # Pre-trained model weights
│   ├── best_densenet121_model.pth
│   ├── best_mobilenetv2_model.pth
│   ├── best_resnet50_model.pth
│   └── best_nasnetmobile_model.pth
├── static/                         # Static web assets
│   ├── css/
│   │   └── style.css
│   ├── images/
│   │   └── uploads/               # User uploaded images
│   └── js/
│       └── main.js
├── templates/
│   └── index.html                 # Web interface template
├── .gitignore                      # Git ignore file (excludes generated images)
└── README.md                       # This file
```

## 📝 Generated Files (Not Tracked in Git)

The `static/images/` directory contains **dynamically generated files** during inference:

- `clean_*.jpg/png/webp` - Preprocessed images (hair-removed, normalized)
- `saliency_*.jpg/png/webp` - Saliency maps for each model
- `uploads/` - Temporary uploaded image cache

**These files are NOT tracked in git** (see `.gitignore`). They are temporary/cache files generated during inference and can be safely deleted. Use the cleanup endpoint to remove them:

```bash
curl -X POST http://localhost:5000/api/cleanup
```

## 🛠 Tech Stack

- **Deep Learning**: PyTorch, torchvision, timm
- **Image Processing**: OpenCV (cv2)
- **Web Framework**: Flask
- **Python**: 3.8+
- **Numerical Computing**: NumPy

## 📦 Requirements

Install dependencies using:

```bash
pip install -r requirements.txt
```

Key dependencies:

- `torch` - Deep learning framework
- `torchvision` - PyTorch vision utilities
- `timm` - PyTorch Image Models
- `opencv-python` - Image processing
- `Flask` - Web application framework
- `numpy` - Numerical computations

## 🚀 Installation & Setup

### 1. Clone/Download the Project

```bash
cd "Melanoma detection"
```

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install torch torchvision opencv-python Flask numpy timm
```

### 4. Verify Model Files

Ensure all four pre-trained models are present in the `models/` directory:

- `best_densenet121_model.pth`
- `best_mobilenetv2_model.pth`
- `best_resnet50_model.pth`
- `best_nasnetmobile_model.pth`

## 💻 Usage

### Running the Web Application

```bash
python app.py
```

The application will start on `http://localhost:5000`

Then:

1. Open your browser and navigate to the URL above
2. Upload a skin lesion image (PNG, JPG, JPEG, or WEBP)
3. View predictions from all 4 models with confidence scores and saliency maps

### Running Tests

```bash
python test_app.py
```

This generates a synthetic test image and runs the complete pipeline to validate:

- Model initialization
- Image preprocessing
- Inference on all models
- Saliency map generation
- Output file writing

## 🧠 Model Architecture Details

### DenseNet121

- Architecture: Densely connected convolutional neural network
- Pre-trained: ImageNet weights
- Custom classifier: Dropout(0.3) → Linear(1024, 1)

### MobileNetV2

- Architecture: Lightweight mobile-friendly CNN
- Pre-trained: ImageNet weights
- Custom classifier: Dropout(0.3) → Linear(1280, 1)
- Advantage: Fast inference, lower memory footprint

### ResNet50

- Architecture: 50-layer Residual Network
- Pre-trained: ImageNet weights
- Custom classifier: Dropout(0.3) → Linear(2048, 1)

### NASNetMobile (MNASNet_100)

- Architecture: Neural Architecture Search derived network
- Pre-trained: ImageNet weights
- Custom classifier: Dropout(0.3) → Linear(1280, 1)
- Advantage: Optimized for mobile deployment

## 🔍 Preprocessing Pipeline

1. **Color Space Conversion**: BGR → RGB
2. **Hair Removal**:
   - Morphological Black Hat operation
   - Thresholding and morphological opening
   - Inpainting with Telea algorithm
3. **Color Normalization**:
   - Convert to HSV color space
   - Apply CLAHE to V channel
   - Convert back to RGB
4. **Resizing**: 224×224 pixels using area interpolation
5. **Normalization**: ImageNet normalization (mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225])

## 📊 Prediction Output

Each model prediction includes:

- **Label**: "Melanoma" or "Benign"
- **Confidence**: Percentage confidence (0-100%)
- **Probability**: Raw sigmoid output (0-1)
- **Latency**: Inference time in milliseconds
- **Saliency Map URL**: Visual explanation of prediction

## 🔐 API Endpoints

### POST `/api/predict`

Upload an image and get predictions from all models.

**Request:**

```
Content-Type: multipart/form-data
- image: binary file
```

**Response:**

```json
{
  "status": "success",
  "original_image_url": "/static/images/uploads/...",
  "clean_image_url": "/static/images/clean_...",
  "predictions": {
    "densenet121": {
      "label": "Melanoma",
      "confidence": 85.3,
      "probability": 0.853,
      "latency_ms": 42.5,
      "saliency_url": "/static/images/saliency_..."
    },
    ...
  }
}
```

### GET `/`

Returns the web interface HTML.

### GET `/api/training-curves`

Returns training curves visualization (if available).

### POST `/api/debug-predict`

Debug endpoint for detailed prediction information. Prints comprehensive debug output to the server console/terminal.

**Request:**

```
Content-Type: multipart/form-data
- image: binary file
- model_name: (optional) specific model to debug (e.g., "densenet121")
```

**Response:**

```json
{
  "status": "success",
  "message": "Debug info printed to console/terminal"
}
```

**Console Output Example:**

```
============================================================
DEBUG PREDICTION OUTPUT
============================================================

Model       : DENSENET121
Raw Logit   : 0.847293
Probability : 0.700245
Threshold   : 0.489777
Confidence  : 70.02%
Decision    : MELANOMA ✓

Model       : MOBILENETV2
Raw Logit   : 0.623418
Probability : 0.650312
Threshold   : 0.451248
Confidence  : 65.03%
Decision    : MELANOMA ✓

============================================================
```

### POST `/api/cleanup`

Clean up all generated image files (preprocessed images, saliency maps, and uploads). These are temporary cache files not needed after inference.

**Request:**

```
POST /api/cleanup
```

**Response:**

```json
{
  "status": "success",
  "message": "Cleaned up 156 generated image files"
}
```

## 📝 Notes

- Models are loaded on CPU for consistency in web server environments
- Maximum file upload size: 16MB
- Supported formats: PNG, JPG, JPEG, WEBP
- All images are preprocessed consistently with training data
- **Model-specific thresholds** are optimized for recall ≥ 0.90 (minimizing false negatives)

## 🧪 Testing

The test suite (`test_app.py`) validates:
✓ Model initialization success
✓ Synthetic image creation
✓ Preprocessing pipeline correctness
✓ Inference execution across all 4 models
✓ Saliency map generation
✓ Output file persistence on disk

## 📄 License

[Add license information here]

## 👨‍💻 Author

[Add author information here]

## 📧 Support

For issues or questions, please [add contact information or issue tracker link]
