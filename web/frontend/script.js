// Stock Prediction Platform JavaScript

document.addEventListener('DOMContentLoaded', function() {
    const form = document.getElementById('predictionForm');
    const results = document.getElementById('results');
    const output = document.getElementById('predictionOutput');

    form.addEventListener('submit', async function(e) {
        e.preventDefault();
        
        const ticker = document.getElementById('ticker').value.toUpperCase();
        
        try {
            // Show loading state
            output.innerHTML = '<p>Making prediction...</p>';
            results.style.display = 'block';
            
            // Make API call to prediction endpoint
            const response = await fetch('/api/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ ticker: ticker })
            });
            
            if (!response.ok) {
                throw new Error('Prediction failed');
            }
            
            const data = await response.json();
            
            // Display results
            output.innerHTML = `
                <div class="prediction-result">
                    <h4>Prediction for ${ticker}</h4>
                    <p><strong>Direction:</strong> ${data.prediction}</p>
                    <p><strong>Confidence:</strong> ${(data.confidence * 100).toFixed(1)}%</p>
                    <p><strong>Timestamp:</strong> ${new Date().toLocaleString()}</p>
                </div>
            `;
            
        } catch (error) {
            output.innerHTML = `<p style="color: red;">Error: ${error.message}</p>`;
        }
    });
});

// Utility functions for future enhancements
function formatPrediction(prediction) {
    return prediction === 'up' ? '📈 Bullish' : '📉 Bearish';
}

function getConfidenceColor(confidence) {
    if (confidence >= 0.8) return '#22c55e'; // Green
    if (confidence >= 0.6) return '#f59e0b'; // Orange
    return '#ef4444'; // Red
}
