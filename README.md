# Semi-Supervised Web Service Classification (Major Project)

## Project Overview

### Problem Statement
Web service classification is crucial for API discovery, service composition, and automated API management. Traditional supervised learning approaches require large amounts of labeled data, which is expensive and time-consuming to obtain. This project addresses this challenge by implementing **Semi-Supervised Learning (SSL)** techniques to classify web services using limited labeled data combined with abundant unlabeled data.

### Core Idea
The project leverages the **APIs.guru OpenAPI Directory** as a real-world dataset containing thousands of API specifications. By using **sentence embeddings** (BERT-based) to represent API descriptions and metadata, and applying advanced SSL algorithms like **Label Propagation** and **Self-Training**, we can achieve accurate classification with minimal labeled examples.

## Key Features

### Data Source
- **APIs.guru OpenAPI Directory**: A comprehensive collection of real-world API specifications
- **Rich Metadata**: Includes API descriptions, categories, and technical specifications
- **Large Scale**: Thousands of APIs available for training and evaluation

### Technical Approach
- **Sentence Embeddings**: Uses `sentence-transformers/all-MiniLM-L6-v2` for semantic text representation
- **Semi-Supervised Learning**:
  - **Label Propagation**: Graph-based SSL using RBF kernel
  - **Advanced Self-Training**: Custom pseudo-labeling with dynamic confidence thresholds
- **Interactive Web App**: Streamlit-based interface for real-time predictions

### Machine Learning Pipeline
1. **Data Collection**: Fetch and preprocess API metadata from APIs.guru
2. **Feature Engineering**: Generate sentence embeddings from API descriptions
3. **SSL Training**:
   - Hide labels for 70% of training data (simulating unlabeled scenario)
   - Apply Label Propagation and Self-Training algorithms
4. **Model Evaluation**: Compare SSL performance against supervised baselines
5. **Deployment**: Serve models via Streamlit web interface

## Methodology

### Semi-Supervised Learning Framework

#### Label Propagation
- **Algorithm**: Graph-based SSL using similarity graphs
- **Kernel**: RBF kernel with gamma parameter for similarity computation
- **Process**: Propagates labels from labeled to unlabeled samples through the embedding graph

#### Advanced Self-Training
- **Pseudo-Labeling**: Iteratively generates confident predictions for unlabeled data
- **Dynamic Thresholding**: Starts with high confidence threshold (0.9), gradually decreases to 0.6
- **Curriculum Learning**: Begins with very confident samples (easy examples), progressively includes harder ones
- **Class Balancing**: Limits pseudo-labeled samples per class to prevent bias
- **Iterative Refinement**: Re-trains classifier with expanded labeled set each iteration

#### Hybrid SSL Decision Strategy
- **Dual-Teacher Model**: LogisticRegression + GradientBoostingClassifier agreement
- **Graph Propagation Validation**: Label Propagation cross-validation for pseudo-labels
- **Agreement-Based Acceptance**: Only accepts pseudo-labels when both classifiers and graph agree
- **Consistency Training**: Text augmentations ensure robust pseudo-labeling

#### Ensemble Classification Engine
- **Multi-Model Combination**: LogisticRegression, SVM, RandomForest
- **Soft Voting**: Probability-weighted ensemble predictions
- **Robust Predictions**: Improved accuracy through model diversity
- **Confidence Estimation**: Enhanced prediction reliability

#### Performance & Scalability Analysis
- **Memory Monitoring**: RAM usage tracking with `tracemalloc` and `psutil`
- **Timing Analysis**: Training, inference, and embedding generation benchmarks
- **Scalability Testing**: Performance evaluation across different dataset sizes
- **Throughput Measurement**: Requests per second and latency analysis

#### Security & Noise Robustness
- **Noise Injection**: Typos, missing words, structural perturbations
- **Adversarial Attacks**: Text-based adversarial examples testing
- **Robustness Evaluation**: Model performance under noisy conditions
- **Security Assessment**: Vulnerability analysis against malicious inputs

### Data Processing
- **Text Preprocessing**: Clean and normalize API descriptions
- **Embedding Generation**: Transform text into 384-dimensional vectors
- **Label Encoding**: Convert categorical labels to numerical format
- **Train/Test Split**: 80/20 split with SSL simulation on training portion

## Installation & Setup

### Prerequisites
- Python 3.8+
- Virtual environment (recommended)

### Installation Steps
```bash
# Clone the repository
git clone <repository-url>
cd ssl_wsc_major_project

# Create virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Data Preparation
```bash
# Run data pipeline to fetch and process APIs.guru data
python -m ssl_wsc.data_pipeline

# Train SSL models
python -m ssl_wsc.train_pipeline
```

### Running the Web App
```bash
# Launch Streamlit application
streamlit run ssl_wsc/app_streamlit.py
```

## Project Structure

```
ssl_wsc/
├── __init__.py              # Package initialization
├── config.py                # Project configuration and hyperparameters
├── api_client.py            # APIs.guru data fetching utilities
├── data_pipeline.py         # Data collection and preprocessing
├── features.py              # Feature engineering (embeddings)
├── ssl_models.py            # SSL algorithm implementations
├── advanced_ssl_models.py   # Advanced SSL with dual-teacher and hybrid strategies
├── ensemble_models.py       # Ensemble classification engine
├── performance_analysis.py  # Performance and scalability analysis
├── noise_robustness.py      # Security and noise robustness testing
├── train_pipeline.py        # Model training orchestration
├── predict.py               # Inference and model deployment
└── app_streamlit.py         # Web application interface

models/                      # Trained model artifacts
artifacts/                   # Intermediate processing outputs
requirements.txt             # Python dependencies
README.md                    # Project documentation
```

## Configuration

Key hyperparameters defined in `config.py`:
- **Data**: MAX_APIS=3000, UNLABELED_FRACTION=0.7
- **Embeddings**: sentence-transformers/all-MiniLM-L6-v2
- **Label Propagation**: gamma=20.0, max_iter=1000
- **Self-Training**: threshold_start=0.9, max_iter=15
- **Curriculum Learning**: start_threshold=0.95, end_threshold=0.6, steps=10
- **Hybrid SSL**: agreement_threshold=0.8, use_graph_propagation=True
- **Ensemble**: models=["logistic", "svm", "rf"], voting="soft"
- **Performance**: measure_performance=True, log_memory_usage=True
- **Noise Robustness**: injection_rate=0.1, adversarial_perturbations=True

## Usage Examples

### Web Interface
1. Access the Streamlit app at `http://localhost:8501`
2. Enter API description in the text area
3. Select model type (Self-Training or Label Propagation)
4. Click "Predict Category" to get classification results

### Programmatic Usage
```python
from ssl_wsc.predict import DeployedClassifier

# Load trained models
clf = DeployedClassifier()

# Predict with Self-Training
label, confidence = clf.predict_with_st("REST API for cloud storage...")

# Predict with Label Propagation
label, confidence = clf.predict_with_lp("REST API for cloud storage...")
```

## Results & Evaluation

### Performance Metrics
- **Accuracy**: SSL models achieve competitive performance with limited labeled data
- **Confidence Scores**: Provides prediction confidence for decision-making
- **Classification Report**: Detailed per-class precision, recall, and F1-scores

### Comparative Analysis
- **Supervised Baseline**: Logistic Regression on fully labeled data
- **SSL Improvements**: Performance gains with 70% unlabeled data utilization
- **Model Comparison**: Self-Training vs Label Propagation effectiveness

## Future Enhancements

### Potential Improvements
- **Advanced Embeddings**: Experiment with larger transformer models (RoBERTa, GPT)
- **Multi-Modal Features**: Incorporate API schema structure and endpoint patterns
- **Active Learning**: Human-in-the-loop label acquisition strategies
- **Scalability**: Distributed training for larger datasets
- **Real-time Updates**: Continuous learning from new API registrations

### Research Directions
- **Domain Adaptation**: Transfer learning across different API ecosystems
- **Few-Shot Learning**: Extreme low-resource scenarios
- **Explainability**: Model interpretation for API classification decisions

## Contributing

### Development Setup
1. Fork the repository
2. Create a feature branch
3. Make changes with proper documentation
4. Add tests for new functionality
5. Submit a pull request

### Code Standards
- Follow PEP 8 style guidelines
- Add type hints for function signatures
- Include docstrings for all public functions
- Write unit tests for critical components

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- **APIs.guru**: For providing the comprehensive OpenAPI directory
- **Sentence-Transformers**: For efficient text embedding generation
- **Scikit-Learn**: For SSL algorithm implementations
- **Streamlit**: For the interactive web application framework

## Contact

For questions or collaboration opportunities, please reach out to the project maintainers.
