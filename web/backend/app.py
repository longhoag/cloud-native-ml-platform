"""
Flask web application for serving the frontend and API
"""

from flask import Flask, render_template, send_from_directory, jsonify
import os

app = Flask(__name__, 
           static_folder='../frontend', 
           template_folder='../frontend')

@app.route('/')
def index():
    """Serve the main page"""
    return send_from_directory('../frontend', 'index.html')

@app.route('/<path:filename>')
def static_files(filename):
    """Serve static files"""
    return send_from_directory('../frontend', filename)

@app.route('/api/predict', methods=['POST'])
def predict_api():
    """API endpoint for predictions"""
    # This would integrate with the main prediction service
    return jsonify({
        'prediction': 'up',
        'confidence': 0.75,
        'status': 'success'
    })

@app.route('/api/health')
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy'})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=3000, debug=True)
