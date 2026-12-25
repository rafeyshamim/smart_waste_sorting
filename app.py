from flask import Flask, render_template, request, jsonify
import os
from werkzeug.exceptions import RequestEntityTooLarge
from predict import InvalidImageError, ModelNotFoundError, get_classifier

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'gif', 'webp'}

# Create upload folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

@app.route('/')
def home_page():
    """Home page route"""
    return render_template('home.html')

@app.errorhandler(RequestEntityTooLarge)
def upload_too_large(_error):
    """Answer in JSON, which the page expects"""
    return jsonify({'error': 'The file is too large. The limit is 16 MB.'}), 413

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and prediction"""
    if 'photo' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['photo']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type'}), 400
    
    # Visitors get a fixed message. The details go to the log only.
    try:
        result = get_classifier().predict_from_bytes(file.read())
    except InvalidImageError as e:
        app.logger.info('Upload rejected: %s', e)
        return jsonify({'error': 'The file is not a readable image, or it is too large.'}), 400
    except ModelNotFoundError as e:
        app.logger.error('%s', e)
        return jsonify({'error': 'The trained model is not installed, so no prediction is possible.'}), 503
    except Exception:
        app.logger.exception('Prediction failed')
        return jsonify({'error': 'The image could not be analyzed.'}), 500
    
    return jsonify({
        'success': True,
        'prediction': {
            'class': result['class'],
            'confidence': round(result['confidence'] * 100, 2),
            'all_probabilities': result['all_probabilities']
        }
    })

def run_options():
    """Local and without debugger by default. The debugger lets visitors run code."""
    return {
        'host': os.environ.get('HOST', '127.0.0.1'),
        'port': int(os.environ.get('PORT', '5000')),
        'debug': os.environ.get('FLASK_DEBUG', '').lower() in ('1', 'true'),
    }

if __name__ == '__main__':
    app.run(**run_options())
