# Intrusion Detection Agent

An AI-driven anomaly detection system for network security using advanced autoencoders with attention mechanisms.

## Features

- **Advanced Autoencoder**: Deep learning model with residual connections and multi-head attention
- **Feature Engineering**: Automatic creation of network flow features
- **Interactive Dashboard**: Streamlit-based visualization and analysis
- **Real-time Detection**: Fast anomaly detection on network logs
- **AI-Powered Explanations**: Google Gemini AI provides detailed security analysis and recommendations

## Quick Start

### Training the Model
```bash
python run_training.py
```

### Running the Dashboard
```bash
python run_dashboard.py
```

### Setting up AI Explanations (Optional)
1. Get API key from: https://makersuite.google.com/app/apikey
2. Set environment variable: `export GEMINI_API_KEY=your_api_key`
3. Enable "🤖 AI Explanations" checkbox in the dashboard sidebar

## Project Structure

```
intrusion_agent/
├── data/                    # UNSW-NB15 datasets
├── models/                  # Trained model files
├── src/
│   ├── models/             # Model definitions and detectors
│   ├── utils/              # Training utilities
│   ├── dashboard/          # Streamlit dashboard
│   └── api/                # API components (future)
├── main.py                 # Main entry point
├── run_training.py         # Quick training script
├── run_dashboard.py        # Quick dashboard script
└── requirements.txt        # Dependencies
```

## Model Architecture

- **Input**: Network flow features (139+ dimensions)
- **Encoder**: 128 → 64 → 32 → 24 (latent space)
- **Attention**: Multi-head self-attention in latent space
- **Decoder**: 24 → 32 → 64 → 128 → input
- **Features**: Residual connections, batch normalization, dropout

## Usage

1. **Train**: `python run_training.py`
2. **Dashboard**: `python run_dashboard.py`
3. **Upload data** or use sample data in the dashboard
4. **Enable AI explanations** in sidebar (if API key configured)
5. **View results** with anomaly scores and AI analysis

## Anomaly Detection

### Primary Method: Advanced Autoencoder
- Neural network with attention mechanism
- Trained on UNSW-NB15 dataset
- Learns normal network patterns
- Detects deviations through reconstruction error
- Feature engineering for richer representations

### Fallback Method: Rule-Based Detection
- Long duration connections
- High packet counts
- Unusual protocols
- High data transfer
- Suspicious port patterns

### AI-Powered Explanations (Optional)
- Google Gemini AI integration for detailed security analysis
- Explains why each anomaly was flagged
- Suggests potential attack vectors and mitigation strategies
- Integrated directly in dashboard (no separate files needed)
- Requires Gemini API key (free tier available)