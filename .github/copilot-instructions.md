Title: Multi-Modal Cloud-Native ML Platform for Stock Price Prediction

1. Problem Statement

Stock price forecasting is influenced by multiple data modalities: numerical market data, financial news text, and visual indicators (e.g., candlestick charts). Existing systems often focus on one modality, limiting predictive accuracy. We propose an MVP cloud-native ML platform that integrates these data sources to deliver real-time, scalable stock prediction services.

2. Objectives (MVP-Oriented)
	•	Build a multi-modal ML pipeline that ingests:
	•	Structured market data (OHLC, volume, indicators)
	•	Text (news headlines, tweets) via transformer NLP
	•	Images (candlestick chart snapshots) via CNNs
	•	Integrate outputs with a simple ensemble model for prediction.
	•	Deploy on AWS + GCP with containerized services.
	•	Ensure scalability and basic observability.
	•	Deliver a simple demo web app showing predicted next-day stock price movement (up/down).

3. Architecture (MVP Simplified)

Data Flow (Pipeline):
	1.	Data Ingestion:
	•	Market data → S3/BigQuery
	•	News/Tweets → Lambda → S3
	•	Charts (generated locally) → S3
	2.	Preprocessing:
	•	Structured data: feature engineering in SageMaker Processing
	•	Text: BERT embeddings
	•	Images: CNN feature extraction
	3.	Model Training (Distributed optional for MVP):
	•	Train each modality model separately
	•	Fuse outputs with late-fusion ensemble (simple dense layer)
	4.	Deployment:
	•	Models served with SageMaker Endpoint + GCP Cloud Run
	•	Auto-scaling enabled (basic thresholds)
	•	Serverless Lambda for lightweight tasks (e.g., preprocessing triggers)
	5.	Monitoring:
	•	CloudWatch + GCP Logging for metrics
	•	Simple alert if inference latency > threshold

4. ML Methods (MVP Version)
	•	Structured Data: Random Forest or XGBoost with feature engineering
	•	Text Data: Pre-trained BERT (fine-tuned on financial sentiment)
	•	Images: Lightweight CNN (ResNet-18) trained on candlestick chart images
	•	Fusion: Ensemble model combining outputs with weighted average or logistic regression
	•	Optimization (Optional for MVP): AutoML for hyperparameter tuning

5. Evaluation
	•	Metrics: Accuracy, F1-score, and MSE for price prediction
	•	MVP Goal: Predict up vs down movement (binary classification)
	•	Validation: Use public datasets (Yahoo Finance, FinBERT sentiment datasets)
	•	Demo:
	•	Web UI where user selects a stock ticker
	•	Backend fetches latest data, runs pipeline, outputs:
	•	Predicted movement (up/down)
	•	Confidence score
	•	Short explanation (e.g., “News sentiment negative, chart shows downtrend”)

The project should use:
- poetry for file dependencies
- loguru for logging