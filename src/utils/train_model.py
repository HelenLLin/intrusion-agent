import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import pickle
from pathlib import Path
import os

# Define paths
DATA_DIR = Path(".")
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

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

# Keep the simple version as fallback
class Autoencoder(nn.Module):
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

# Advanced Data Preprocessor with feature engineering
class AdvancedDataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        self.is_fitted = False
        self.feature_importance = None
        
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Advanced feature engineering with robust type handling"""
        df_eng = df.copy()
        
        # Convert ALL columns to proper numeric types first, handling strings
        for col in df_eng.columns:
            if col not in ['attack_cat', 'label', 'id']:
                try:
                    # Try to convert to numeric, if fails keep as string for later encoding
                    df_eng[col] = pd.to_numeric(df_eng[col], errors='coerce').fillna(0)
                except:
                    # Keep as string if conversion fails
                    pass
        
        # Only create engineered features for columns that are actually numeric
        numeric_cols = df_eng.select_dtypes(include=[np.number]).columns
        
        # Network flow features (only if columns exist and are numeric)
        if 'sbytes' in numeric_cols and 'dbytes' in numeric_cols:
            try:
                df_eng['total_bytes'] = df_eng['sbytes'] + df_eng['dbytes']
                df_eng['bytes_ratio'] = df_eng['sbytes'] / (df_eng['dbytes'] + 1e-8)
                df_eng['bytes_diff'] = np.abs(df_eng['sbytes'] - df_eng['dbytes'])
            except:
                pass
        
        # Packet features
        if 'spkts' in numeric_cols and 'dpkts' in numeric_cols:
            try:
                df_eng['total_packets'] = df_eng['spkts'] + df_eng['dpkts']
                df_eng['packet_ratio'] = df_eng['spkts'] / (df_eng['dpkts'] + 1e-8)
                if 'total_bytes' in df_eng.columns:
                    df_eng['avg_packet_size'] = df_eng['total_bytes'] / (df_eng['total_packets'] + 1e-8)
            except:
                pass
        
        # Duration-based features
        if 'dur' in numeric_cols:
            try:
                df_eng['duration_log'] = np.log1p(np.abs(df_eng['dur']))
                df_eng['duration_sqrt'] = np.sqrt(np.abs(df_eng['dur']))
            except:
                pass
        
        # Rate-based features
        if 'rate' in numeric_cols:
            try:
                df_eng['rate_log'] = np.log1p(np.abs(df_eng['rate']))
                df_eng['rate_sqrt'] = np.sqrt(np.abs(df_eng['rate']))
            except:
                pass
        
        # TTL features
        if 'sttl' in numeric_cols and 'dttl' in numeric_cols:
            try:
                df_eng['ttl_sum'] = df_eng['sttl'] + df_eng['dttl']
                df_eng['ttl_diff'] = np.abs(df_eng['sttl'] - df_eng['dttl'])
            except:
                pass
        
        # Load features
        if 'sload' in numeric_cols and 'dload' in numeric_cols:
            try:
                df_eng['total_load'] = df_eng['sload'] + df_eng['dload']
                df_eng['load_ratio'] = df_eng['sload'] / (df_eng['dload'] + 1e-8)
            except:
                pass
        
        # Statistical features for numeric columns (only for truly numeric columns)
        numeric_cols_after = df_eng.select_dtypes(include=[np.number]).columns
        for col in numeric_cols_after:
            if col not in ['attack_cat', 'label', 'id'] and df_eng[col].dtype in [np.int64, np.float64]:
                try:
                    df_eng[f'{col}_squared'] = df_eng[col] ** 2
                    df_eng[f'{col}_log'] = np.log1p(np.abs(df_eng[col]))
                except (ValueError, TypeError):
                    # Skip if column can't be processed
                    continue
        
        return df_eng

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """Fit and transform with advanced preprocessing"""
        # Apply feature engineering first
        df_eng = self.engineer_features(df)
        
        # Identify categorical and numerical features
        categorical_features = ['proto', 'service', 'state']
        exclude_features = ['attack_cat', 'label', 'id']
        
        # Get all numerical features (exclude categorical and target features)
        numerical_features = []
        for col in df_eng.columns:
            if col not in categorical_features and col not in exclude_features:
                # Check if column is numeric
                try:
                    pd.to_numeric(df_eng[col], errors='raise')
                    numerical_features.append(col)
                except (ValueError, TypeError):
                    # If not numeric, treat as categorical
                    categorical_features.append(col)
                    print(f"Treating '{col}' as categorical feature")

        # Handle categorical features first
        df_processed = df_eng.copy()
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
        """Transform new data with advanced preprocessing"""
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before transforming new data")
        
        # Apply feature engineering first
        df_eng = self.engineer_features(df)
        
        df_processed = df_eng.copy()
        
        # Handle categorical features
        for feature in self.label_encoders.keys():
            if feature in df_processed.columns:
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
class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        self.is_fitted = False

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        # Train ONLY on minimal Streamlit/core features
        minimal_features = ['dur', 'proto', 'spkts', 'sbytes']
        # Keep only available minimal features
        available = [c for c in minimal_features if c in df.columns]
        df_processed = df[available].copy()

        # Encode only 'proto' if present
        if 'proto' in df_processed.columns:
            le = LabelEncoder()
            df_processed['proto'] = df_processed['proto'].astype(str).fillna('unknown')
            df_processed['proto'] = le.fit_transform(df_processed['proto'])
            self.label_encoders['proto'] = le

        # Ensure numeric types
        for col in df_processed.columns:
            df_processed[col] = pd.to_numeric(df_processed[col], errors='coerce').fillna(0)

        self.feature_names = df_processed.columns.tolist()

        scaled_data = self.scaler.fit_transform(df_processed)
        self.is_fitted = True
        return scaled_data

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before transforming new data")

        # Keep only trained feature columns; add missing as 0
        df_processed = df.copy()
        for col in self.feature_names:
            if col not in df_processed.columns:
                df_processed[col] = 0

        # Encode proto using trained encoder
        if 'proto' in self.feature_names and 'proto' in df_processed.columns and 'proto' in self.label_encoders:
            le = self.label_encoders['proto']
            df_processed['proto'] = df_processed['proto'].astype(str).fillna('unknown')
            unknown = set(df_processed['proto'].unique()) - set(le.classes_)
            if unknown:
                df_processed['proto'] = df_processed['proto'].replace(list(unknown), le.classes_[0])
            df_processed['proto'] = le.transform(df_processed['proto'])

        # Ensure numeric
        for col in self.feature_names:
            df_processed[col] = pd.to_numeric(df_processed[col], errors='coerce').fillna(0)

        df_final = df_processed[self.feature_names].copy()
        return self.scaler.transform(df_final)

def load_sample_data(data_files: list, sample_size: int = 50000) -> pd.DataFrame:
    """Load a sample of data from the large files for faster training"""
    print(f"Loading sample data (max {sample_size:,} rows per file)...")
    
    # Define column names for UNSW-NB15 dataset (139 columns total)
    column_names = [
        'id', 'dur', 'proto', 'service', 'state', 'spkts', 'dpkts', 'sbytes', 'dbytes', 'rate',
        'sttl', 'dttl', 'sload', 'dload', 'sloss', 'dloss', 'sinpkt', 'dinpkt', 'sjit', 'djit',
        'swin', 'stcpb', 'dtcpb', 'dwin', 'tcprtt', 'synack', 'ackdat', 'smean', 'dmean', 'trans_depth',
        'response_body_len', 'ct_srv_src', 'ct_state_ttl', 'ct_dst_ltm', 'ct_src_dport_ltm', 'ct_dst_sport_ltm',
        'ct_dst_src_ltm', 'is_ftp_login', 'ct_ftp_cmd', 'ct_flw_http_mthd', 'ct_src_ltm', 'ct_srv_dst',
        'is_sm_ips_ports', 'attack_cat', 'label'
    ]
    
    all_dfs = []
    for file in data_files:
        if not file.exists():
            print(f"Warning: {file} not found, skipping...")
            continue
            
        print(f"Loading {file.name}...")
        try:
            # Load with defined column names (no header in the files)
            df = pd.read_csv(file, nrows=sample_size, header=None, names=column_names, low_memory=False)
            all_dfs.append(df)
            print(f"  Loaded {len(df):,} rows from {file.name}")
        except Exception as e:
            print(f"  Error loading {file.name}: {e}")
            continue
    
    if not all_dfs:
        raise ValueError("No data files could be loaded")
    
    combined_df = pd.concat(all_dfs, ignore_index=True)
    print(f"Combined data shape: {combined_df.shape}")
    return combined_df

def train_model(data_files: list = None, epochs: int = 30, batch_size: int = 256, sample_size: int = 75000):
    """Main training function using ONLY original UNSW-NB15 features"""
    if data_files is None:
        # Use the four large datasets from data directory
        data_files = [
            DATA_DIR / "data" / "UNSW-NB15_1.csv",
            DATA_DIR / "data" / "UNSW-NB15_2.csv", 
            DATA_DIR / "data" / "UNSW-NB15_3.csv",
            DATA_DIR / "data" / "UNSW-NB15_4.csv"
        ]
    
    print(f"Starting training on {len(data_files)} datasets using MINIMAL features: dur, proto, spkts, sbytes")
    print(f"Training parameters: epochs={epochs}, batch_size={batch_size}, sample_size={sample_size:,}")
    
    # Load sample data
    combined_df = load_sample_data(data_files, sample_size)
    
    # Split into features and labels
    labels = combined_df['label'].values
    # Keep only minimal features used by Streamlit/dashboard
    minimal_features = ['dur', 'proto', 'spkts', 'sbytes']
    # Create missing columns if not present
    for col in minimal_features:
        if col not in combined_df.columns:
            combined_df[col] = 0
    features_df = combined_df[minimal_features].copy()
    
    # Use simple preprocessor - NO feature engineering
    preprocessor = DataPreprocessor()
    print(f"Using minimal feature set: {features_df.shape[1]} features -> {features_df.columns.tolist()}")
    
    # Preprocess data
    scaled_features = preprocessor.fit_transform(features_df)
    print(f"Scaled features shape: {scaled_features.shape}")
    
    # Create anomaly detection dataset (only normal samples for training)
    normal_mask = labels == 0
    normal_train_data = scaled_features[normal_mask]
    print(f"Normal samples for training: {len(normal_train_data):,}")
    
    # Split normal data into training and validation
    train_data, val_data = train_test_split(normal_train_data, test_size=0.2, random_state=42)
    print(f"Training data shape: {train_data.shape}, Validation data shape: {val_data.shape}")
    
    # Model configuration (simplified for original features only)
    input_dim = train_data.shape[1]
    hidden_dims = [64, 32]       # Two hidden layers
    latent_dim = 16              # Standard latent space
    learning_rate = 0.0005       # Standard learning rate
    patience = 8                 # Standard patience
    
    # Initialize model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Autoencoder(input_dim, hidden_dims, latent_dim).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    criterion = nn.MSELoss(reduction='mean')
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)
    
    # Data loaders
    train_dataset = TensorDataset(torch.FloatTensor(train_data))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataset = TensorDataset(torch.FloatTensor(val_data))
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"Training model on {device}...")
    print(f"Model architecture: {input_dim} -> {' -> '.join(map(str, hidden_dims))} -> {latent_dim} -> {' -> '.join(map(str, reversed(hidden_dims)))} -> {input_dim}")
    
    best_val_loss = float('inf')
    patience_counter = 0
    train_losses = []
    val_losses = []
    
    for epoch in range(epochs):
        # Training
        model.train()
        epoch_train_loss = 0
        for batch in train_loader:
            inputs = batch[0].to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, inputs)
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item()
        
        avg_train_loss = epoch_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        
        # Validation
        model.eval()
        epoch_val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                inputs = batch[0].to(device)
                outputs = model(inputs)
                loss = criterion(outputs, inputs)
                epoch_val_loss += loss.item()
        
        avg_val_loss = epoch_val_loss / len(val_loader)
        val_losses.append(avg_val_loss)
        
        # Learning rate scheduling
        scheduler.step(avg_val_loss)
        
        print(f"Epoch {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Early stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            # Save best model
            torch.save({
                'model_state_dict': model.state_dict(),
                'input_dim': input_dim,
                'hidden_dims': hidden_dims,
                'latent_dim': latent_dim,
                'threshold': None,  # Will be calculated after training
                'training_info': {
                    'epochs': epoch + 1,
                    'best_val_loss': best_val_loss,
                    'train_losses': train_losses,
                    'val_losses': val_losses
                }
            }, MODELS_DIR / "autoencoder_model.pth")
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1} due to no improvement in validation loss.")
            break
    
    print("Training completed. Calculating anomaly threshold...")
    
    # Load the best model to calculate threshold
    best_model_data = torch.load(MODELS_DIR / "autoencoder_model.pth", map_location=device)
    model.load_state_dict(best_model_data['model_state_dict'])
    model.eval()
    
    # Calculate threshold on training data
    reconstruction_errors = []
    with torch.no_grad():
        for batch in train_loader:
            inputs = batch[0].to(device)
            outputs = model(inputs)
            error = torch.mean((inputs - outputs)**2, dim=1)
            reconstruction_errors.extend(error.cpu().numpy())
    
    threshold = np.percentile(reconstruction_errors, 95)  # 95th percentile
    print(f"Calculated anomaly threshold: {threshold:.4f}")
    
    # Update the saved model with the threshold
    best_model_data['threshold'] = threshold
    torch.save(best_model_data, MODELS_DIR / "autoencoder_model.pth")
    
    # Save preprocessor
    with open(MODELS_DIR / "preprocessor.pkl", 'wb') as f:
        pickle.dump({
            'scaler': preprocessor.scaler,
            'label_encoders': preprocessor.label_encoders,
            'feature_names': preprocessor.feature_names,
            'is_fitted': preprocessor.is_fitted
        }, f)
    
    print("Model and preprocessor saved successfully.")
    print("Training complete!")
    print(f"Final model saved as: {MODELS_DIR / 'autoencoder_model.pth'}")
    print(f"Preprocessor saved as: {MODELS_DIR / 'preprocessor.pkl'}")

if __name__ == "__main__":
    # Run with original UNSW-NB15 features only - no feature engineering!
    train_model(
        epochs=30,
        batch_size=256,
        sample_size=75000
    )
