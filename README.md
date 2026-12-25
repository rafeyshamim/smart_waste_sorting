# Smart Waste Sorting App

An intelligent waste classification application that uses deep learning to classify waste images into six categories: glass, paper, cardboard, plastic, metal, and trash.

## Features

- 🖼️ Image upload and classification
- 🤖 Deep learning-based waste classification using ResNet18
- 📊 Detailed probability scores for all waste categories
- 🎨 Modern and intuitive user interface
- ⚡ Real-time predictions

## Dataset

This app uses the [TrashNet dataset](https://github.com/garythung/trashnet) which contains 2,527 images across 6 categories:
- Glass: 501 images
- Paper: 594 images
- Cardboard: 403 images
- Plastic: 482 images
- Metal: 410 images
- Trash: 137 images

## Accuracy

Measured with the model in this repository on the **test split: 380 images (15%) that were
held back from training**. Reproduce it with:

```bash
python evaluate.py
```

**Test accuracy: 85.0%** (323 of 380). For comparison: 95.7% on the training images and 86.8%
on the validation images, which were used to pick the best epoch.

| Class | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| Glass | 0.759 | 0.868 | 0.810 | 76 |
| Paper | 0.940 | 0.888 | 0.913 | 89 |
| Cardboard | 0.966 | 0.933 | 0.949 | 60 |
| Plastic | 0.853 | 0.795 | 0.823 | 73 |
| Metal | 0.787 | 0.774 | 0.780 | 62 |
| Trash | 0.727 | 0.800 | 0.762 | 20 |
| **Macro average** | **0.839** | **0.843** | **0.840** | **380** |

Confusion matrix (rows: true class, columns: predicted class):

| | Glass | Paper | Cardboard | Plastic | Metal | Trash |
|---|---|---|---|---|---|---|
| **Glass** | 66 | 0 | 0 | 2 | 8 | 0 |
| **Paper** | 2 | 79 | 2 | 3 | 0 | 3 |
| **Cardboard** | 0 | 1 | 56 | 2 | 1 | 0 |
| **Plastic** | 7 | 2 | 0 | 58 | 4 | 2 |
| **Metal** | 10 | 0 | 0 | 3 | 48 | 1 |
| **Trash** | 2 | 2 | 0 | 0 | 0 | 16 |

What to know about these numbers:

- The split has a fixed seed (42), but the original training run did not record its file list,
  and the split also depends on the order of the files. The numbers assume alphabetical order.
  The model supports this: in all six classes it is clearly better on the training part of this
  split than on the held-back part (95.7% against 85.9% for validation and test together). With a
  wrong split both parts would score about the same. `train_model.py` now always sorts the files.
- Glass and metal are mixed up most often. With only 20 test images, the trash row is rough.
- TrashNet photos show one item on a plain background. Expect lower accuracy on everyday photos.

## Installation

1. **Clone or navigate to the project directory:**
   ```bash
   cd smart_waste_sorting
   ```

2. **Install required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Extract the dataset (if not already extracted):**
   The dataset should be extracted automatically, but if needed:
   ```bash
   python -c "import zipfile; z = zipfile.ZipFile('data/trashnet/data/dataset-resized.zip'); z.extractall('data/trashnet/data/')"
   ```

## Training the Model

A trained model is included (`models/waste_classifier.pth`), so this step is optional. To train it again:

```bash
python train_model.py
```

This will:
- Load and preprocess the TrashNet dataset
- Train a ResNet18 model with transfer learning
- Save the trained model to `models/waste_classifier.pth`
- Display training progress and test accuracy

**Note:** Training may take 30-60 minutes depending on your hardware. The model will be automatically saved when validation accuracy improves.

## Running the Application

1. **Start the Flask server:**
   ```bash
   python app.py
   ```

2. **Open your browser and navigate to:**
   ```
   http://localhost:5000
   ```

   The app is only reachable from your own computer and runs without the debugger. Environment
   variables change that: `HOST` (default `127.0.0.1`), `PORT` (default `5000`) and
   `FLASK_DEBUG=1`. Never use `FLASK_DEBUG=1` together with a public `HOST`: the debugger lets
   visitors run code on your computer.

3. **Upload an image** and click "Detect Waste" to get predictions!

## Usage

1. Click "Choose File" to select an image
2. Preview the selected image
3. Click "Detect Waste" to analyze the image
4. View the predicted waste category and confidence scores
5. See probability scores for all waste categories

## Project Structure

```
smart_waste_sorting/
├── app.py                 # Flask application
├── train_model.py         # Model training script
├── predict.py             # Prediction module
├── evaluate.py            # Accuracy on the held-back test images
├── tests/                 # Tests (pip install pytest, then: pytest)
├── requirements.txt       # Python dependencies
├── models/                # Trained model directory (created after training)
│   ├── waste_classifier.pth
│   └── class_mapping.json
├── uploads/               # Upload directory (created automatically)
├── templates/
│   └── home.html         # Web interface
├── static/
│   └── style.css         # Styling
└── data/
    └── trashnet/
        └── data/
            └── dataset-resized/  # Dataset images
```

## Model Architecture

The app uses a ResNet18 convolutional neural network pre-trained on ImageNet, with transfer learning applied to the waste classification task:

- **Base Model:** ResNet18 (ImageNet weights)
- **Input Size:** 224x224 RGB images
- **Output:** 6 classes (glass, paper, cardboard, plastic, metal, trash)
- **Training:** Adam optimizer with learning rate scheduling

## API Endpoints

### POST /predict
Upload an image and get waste classification predictions.

**Request:**
- Method: POST
- Content-Type: multipart/form-data
- Body: `photo` (image file)

**Response:**
```json
{
  "success": true,
  "prediction": {
    "class": "plastic",
    "confidence": 85.23,
    "all_probabilities": {
      "glass": 0.05,
      "paper": 0.02,
      "cardboard": 0.01,
      "plastic": 0.85,
      "metal": 0.04,
      "trash": 0.03
    }
  }
}
```

Errors come as `{"error": "message"}`: `400` for a missing or unreadable image (also over 50
megapixels), `413` for a file over 16 MB, `503` if the trained model file is missing.

## Technologies Used

- **Backend:** Flask (Python)
- **Deep Learning:** PyTorch, Torchvision
- **Image Processing:** Pillow
- **Frontend:** HTML, CSS, JavaScript
- **Dataset:** TrashNet

## Requirements

- Python 3.9+
- The packages in `requirements.txt`

## Notes

- Without the trained model file the app refuses to predict (run `train_model.py` to create it)
- First prediction may take longer as the model loads into memory
- For best results, use clear images of waste items on a white or neutral background
- The app supports common image formats: PNG, JPG, JPEG, GIF, WEBP

## License

This project uses the TrashNet dataset. Please refer to the [TrashNet repository](https://github.com/garythung/trashnet) for dataset licensing information.

## Acknowledgments

- TrashNet dataset by Gary Thung and Mindy Yang
- PyTorch and Torchvision teams
- Flask framework

