"""
Prediction module for waste classification
"""
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
from io import BytesIO
import os

CLASSES = ['glass', 'paper', 'cardboard', 'plastic', 'metal', 'trash']
NUM_CLASSES = len(CLASSES)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'waste_classifier.pth')

IMAGE_FORMATS = ('PNG', 'JPEG', 'GIF', 'WEBP')
# A small file can unpack to a huge picture and use up the memory.
MAX_IMAGE_PIXELS = 50_000_000

class ModelNotFoundError(RuntimeError):
    """The trained model file is missing"""

class InvalidImageError(ValueError):
    """The data is not an image that can be classified"""

def load_image(source):
    """Open an image safely as RGB. The size is checked before unpacking."""
    try:
        with Image.open(source, formats=IMAGE_FORMATS) as image:
            width, height = image.size
            if width * height > MAX_IMAGE_PIXELS:
                raise InvalidImageError(f'image too large: {width}x{height} pixels')
            return image.convert('RGB')
    except InvalidImageError:
        raise
    except Exception as e:
        # Pillow raises many different errors for broken files
        raise InvalidImageError(f'unreadable image: {e}') from e

class WasteClassifier:
    """Waste classification model wrapper"""
    
    def __init__(self, model_path=MODEL_PATH):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self._load_model(model_path)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.classes = CLASSES
    
    def _load_model(self, model_path):
        """Load the trained model"""
        # An untrained model would answer with random classes
        if not os.path.exists(model_path):
            raise ModelNotFoundError(
                f'Trained model not found at {model_path}. Run "python train_model.py" first.'
            )
        
        # Create model architecture
        model = models.resnet18(weights=None)
        num_features = model.fc.in_features
        model.fc = nn.Linear(num_features, NUM_CLASSES)
        
        # weights_only: a manipulated model file cannot run code
        model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
        print(f'Model loaded from {model_path}')
        
        model = model.to(self.device)
        model.eval()
        return model
    
    def predict(self, image_path):
        """
        Predict waste class for an image file
        
        Args:
            image_path: Path to the image file
            
        Returns:
            dict: Prediction results with class name and confidence
        """
        return self._predict_image(load_image(image_path))
    
    def predict_from_bytes(self, image_bytes):
        """
        Predict waste class from image bytes
        
        Args:
            image_bytes: Image file bytes
            
        Returns:
            dict: Prediction results with class name and confidence
        """
        return self._predict_image(load_image(BytesIO(image_bytes)))
    
    def _predict_image(self, image):
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
            confidence, predicted = torch.max(probabilities, 0)
        
        return {
            'class': self.classes[predicted.item()],
            'confidence': confidence.item(),
            'all_probabilities': {
                name: float(probability)
                for name, probability in zip(self.classes, probabilities.cpu())
            }
        }

# Global classifier instance
classifier = None

def get_classifier():
    """Get or create classifier instance"""
    global classifier
    if classifier is None:
        classifier = WasteClassifier()
    return classifier

