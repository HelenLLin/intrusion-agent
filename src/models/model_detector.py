import torch
import torch.nn as nn
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
import pandas as pd

# Advanced Autoencoder with residual connections and attention
class AdvancedAutoencoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list = [128, 64, 32], latent_dim: int = 16):
        super(AdvancedAutoencoder, self).__init__()
        
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        
        # Encoder with residual connections
        self.encoder_layers = nn.ModuleList()
        prev_dim = input_dim
        for i, hidden_dim in enumerate(hidden_dims):
            self.encoder_layers.append(nn.Sequential(
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(0.2)
            ))
            prev_dim = hidden_dim
        
        # Latent layer
        self.latent_layer = nn.Linear(prev_dim, latent_dim)
        
        # Decoder with residual connections
        self.decoder_layers = nn.ModuleList()
        prev_dim = latent_dim
        for hidden_dim in reversed(hidden_dims):
            self.decoder_layers.append(nn.Sequential(
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(0.2)
            ))
            prev_dim = hidden_dim
        
        # Output layer
        self.output_layer = nn.Linear(prev_dim, input_dim)
        
        # Attention mechanism for latent space
        self.attention = nn.MultiheadAttention(latent_dim, num_heads=4, batch_first=True)

    def forward(self, x):
        # Encoder with residual connections
        encoded = x
        encoder_outputs = []
        
        for layer in self.encoder_layers:
            residual = encoded if encoded.shape[1] == layer[0].out_features else None
            encoded = layer(encoded)
            if residual is not None:
                encoded = encoded + residual
            encoder_outputs.append(encoded)
        
        # Latent representation
        latent = self.latent_layer(encoded)
        
        # Self-attention on latent space
        latent_attended, _ = self.attention(latent.unsqueeze(1), latent.unsqueeze(1), latent.unsqueeze(1))
        latent_attended = latent_attended.squeeze(1)
        
        # Decoder with residual connections
        decoded = latent_attended
        decoder_outputs = []
        
        for i, layer in enumerate(self.decoder_layers):
            residual = decoded if decoded.shape[1] == layer[0].out_features else None
            decoded = layer(decoded)
            if residual is not None:
                decoded = decoded + residual
            decoder_outputs.append(decoded)
        
        # Output
        output = self.output_layer(decoded)
        
        return output

# Data Preprocessor class
class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        self.is_fitted = False

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        # Identify categorical and numerical features
        categorical_features = ['proto', 'service', 'state']
        exclude_features = ['attack_cat', 'label', 'id']
        
        # Get all numerical features
        numerical_features = []
        for col in df.columns:
            if col not in categorical_features and col not in exclude_features:
                # Check if column is numeric
                try:
                    pd.to_numeric(df[col], errors='raise')
                    numerical_features.append(col)
                except (ValueError, TypeError):
                    # If not numeric, treat as categorical
                    categorical_features.append(col)
                    print(f"Treating '{col}' as categorical feature")

        # Handle categorical features first
        df_processed = df.copy()
        for feature in categorical_features:
            if feature in df_processed.columns:
                le = LabelEncoder()
                # Convert to string and handle any NaN values
                df_processed[feature] = df_processed[feature].astype(str).fillna('unknown')
                df_processed[feature] = le.fit_transform(df_processed[feature])
                self.label_encoders[feature] = le
        
        # Combine numerical and encoded categorical features
        all_features = numerical_features + categorical_features
        df_final = df_processed[all_features].copy()
        
        # Ensure all features are numeric
        for col in df_final.columns:
            df_final[col] = pd.to_numeric(df_final[col], errors='coerce').fillna(0)
        
        self.feature_names = df_final.columns.tolist()
        
        # Scale the data
        scaled_data = self.scaler.fit_transform(df_final)
        self.is_fitted = True
        return scaled_data

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before transforming new data")
        
        categorical_features = ['proto', 'service', 'state']
        df_processed = df.copy()
        
        for feature in categorical_features:
            if feature in df_processed.columns and feature in self.label_encoders:
                le = self.label_encoders[feature]
                # Convert to string and handle any NaN values
                df_processed[feature] = df_processed[feature].astype(str).fillna('unknown')
                
                # Handle unseen categories
                unique_values = set(df_processed[feature].unique())
                known_values = set(le.classes_)
                unknown_values = unique_values - known_values
                if unknown_values:
                    # Replace unknown values with the first known class
                    df_processed[feature] = df_processed[feature].replace(list(unknown_values), le.classes_[0])
                
                df_processed[feature] = le.transform(df_processed[feature])
        
        # Ensure all features are numeric
        for col in df_processed.columns:
            if col in self.feature_names:
                df_processed[col] = pd.to_numeric(df_processed[col], errors='coerce').fillna(0)
        
        df_final = df_processed[self.feature_names].copy()
        return self.scaler.transform(df_final)

# Keep simple version as fallback
class Autoencoder(nn.Module):
    """Enhanced autoencoder for anomaly detection"""
    def __init__(self, input_dim: int, hidden_dims: list = [64, 32], latent_dim: int = 16):
        super(Autoencoder, self).__init__()
        
        # Encoder: input -> hidden1 -> hidden2 -> latent
        encoder_layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim
        encoder_layers.append(nn.Linear(prev_dim, latent_dim))
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Decoder: latent -> hidden2 -> hidden1 -> input
        decoder_layers = []
        prev_dim = latent_dim
        for hidden_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

class ModelDetector:
    """Simple model-based anomaly detector"""
    
    def __init__(self):
        self.model = None
        self.preprocessor = None
        self.threshold = None
        self.is_loaded = False
    
    def load_model(self, model_path="models/autoencoder_model.pth", preprocessor_path="models/preprocessor.pkl"):
        """Load the trained model and preprocessor"""
        try:
            # Load preprocessor
            with open(preprocessor_path, 'rb') as f:
                preprocessor_data = pickle.load(f)
                # Reconstruct the preprocessor object
                self.preprocessor = DataPreprocessor()
                self.preprocessor.scaler = preprocessor_data['scaler']
                self.preprocessor.label_encoders = preprocessor_data['label_encoders']
                self.preprocessor.feature_names = preprocessor_data['feature_names']
                self.preprocessor.is_fitted = preprocessor_data['is_fitted']
            
            # Load model
            model_data = torch.load(model_path, map_location='cpu')
            
            # Get model dimensions from saved data
            input_dim = model_data.get('input_dim', 49)
            hidden_dims = model_data.get('hidden_dims', [64, 32])
            latent_dim = model_data.get('latent_dim', 16)
            
            # Determine which model architecture to use based on saved keys
            if 'latent_layer.weight' in model_data['model_state_dict']:
                # Advanced model with attention
                self.model = AdvancedAutoencoder(input_dim, hidden_dims, latent_dim)
            else:
                # Simple model
                self.model = Autoencoder(input_dim, hidden_dims, latent_dim)
            self.model.load_state_dict(model_data['model_state_dict'])
            self.model.eval()
            
            # Load threshold
            self.threshold = model_data.get('threshold', 0.5)
            self.is_loaded = True
            
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def preprocess_data(self, data):
        """Preprocess data to match training format"""
        if isinstance(data, dict):
            # Convert single record to DataFrame
            df = pd.DataFrame([data])
        elif isinstance(data, list):
            # Convert list of records to DataFrame
            df = pd.DataFrame(data)
        else:
            df = data
        
        # Select numeric columns (simplified feature selection)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            # If no numeric columns, create dummy features
            df['duration'] = df.get('duration', 1.0)
            df['packets'] = df.get('packets', 100)
            df['bytes'] = df.get('bytes', 1000)
            numeric_cols = ['duration', 'packets', 'bytes']
        
        # Use only available numeric columns
        features = df[numeric_cols].fillna(0)
        
        # Pad or truncate to expected input size (49 features)
        expected_size = 49
        if features.shape[1] < expected_size:
            # Pad with zeros
            padding = np.zeros((features.shape[0], expected_size - features.shape[1]))
            features = np.concatenate([features.values, padding], axis=1)
        elif features.shape[1] > expected_size:
            # Truncate
            features = features.iloc[:, :expected_size].values
        else:
            features = features.values
        
        return features
    
    def detect_anomaly(self, data):
        """Detect anomalies using the trained model"""
        if not self.is_loaded:
            return {"error": "Model not loaded"}
        
        try:
            # Use the saved preprocessor for proper feature engineering
            if isinstance(data, dict):
                df = pd.DataFrame([data])
            elif isinstance(data, list):
                df = pd.DataFrame(data)
            else:
                df = data
            
            # Handle missing features gracefully
            expected_features = self.preprocessor.feature_names
            for feature in expected_features:
                if feature not in df.columns:
                    # Use sensible defaults for missing features
                    if 'log' in feature or 'squared' in feature:
                        df[feature] = 0.0  # Engineered features default to 0
                    elif feature in ['proto', 'service', 'state']:
                        df[feature] = 'unknown'  # Categorical features
                    else:
                        df[feature] = 0  # Numeric features default to 0
            
            # Use the preprocessor that was saved during training
            processed_data = self.preprocessor.transform(df)
            
            # Convert to tensor
            data_tensor = torch.FloatTensor(processed_data)
            
            # Get reconstruction
            with torch.no_grad():
                reconstructed = self.model(data_tensor)
                reconstruction_error = torch.mean((data_tensor - reconstructed) ** 2, dim=1)
                anomaly_scores = reconstruction_error.numpy()
            
            # Determine if anomaly
            is_anomaly = anomaly_scores > self.threshold
            
            return {
                "anomaly_scores": anomaly_scores.tolist(),
                "is_anomaly": is_anomaly.tolist(),
                "threshold": self.threshold,
                "model_used": True
            }
            
        except Exception as e:
            return {"error": f"Detection failed: {e}"}

# Global detector instance
detector = ModelDetector()

def load_detector():
    """Load the model detector"""
    return detector.load_model()

def detect_anomalies(data):
    """Detect anomalies in data"""
    return detector.detect_anomaly(data)
