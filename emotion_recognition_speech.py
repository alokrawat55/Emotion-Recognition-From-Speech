

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import librosa
import librosa.display
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# Deep Learning Libraries
try:
    from tensorflow import keras
    from tensorflow.keras.models import Sequential, Model
    from tensorflow.keras.layers import Dense, Dropout, Activation, Flatten
    from tensorflow.keras.layers import Conv1D, MaxPooling1D, BatchNormalization
    from tensorflow.keras.layers import LSTM, Bidirectional, TimeDistributed
    from tensorflow.keras.utils import to_categorical
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
except ImportError:
    print("TensorFlow/Keras not installed. Install with: pip install tensorflow")
    exit()

# Set random seeds
np.random.seed(42)

class EmotionRecognitionModel:
    """
    Emotion Recognition from Speech using Deep Learning
    Supports multiple architectures: CNN, RNN, LSTM
    """
    
    def __init__(self, model_type='cnn'):
        """
        Initialize the emotion recognition model
        
        Args:
            model_type (str): 'cnn', 'lstm', or 'cnn_lstm'
        """
        self.model_type = model_type
        self.model = None
        self.label_encoder = LabelEncoder()
        self.history = None
        
        # Emotion labels (standard across RAVDESS, TESS, EMO-DB)
        self.emotions = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']
        
    def extract_features(self, audio_path, duration=3, sr=22050):
        """
        Extract MFCC features from audio file
        
        Args:
            audio_path (str): Path to audio file
            duration (int): Duration to extract (seconds)
            sr (int): Sampling rate
            
        Returns:
            numpy.ndarray: MFCC features
        """
        try:
            # Load audio file
            audio, sample_rate = librosa.load(audio_path, duration=duration, sr=sr)
            
            # Extract MFCCs (Mel-Frequency Cepstral Coefficients)
            mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
            
            # Pad or truncate to fixed length
            if mfccs.shape[1] < 130:
                mfccs = np.pad(mfccs, ((0, 0), (0, 130 - mfccs.shape[1])), mode='constant')
            else:
                mfccs = mfccs[:, :130]
            
            return mfccs
            
        except Exception as e:
            print(f"Error extracting features from {audio_path}: {e}")
            return None
    
    def extract_advanced_features(self, audio_path, duration=3, sr=22050):
        """
        Extract multiple audio features for enhanced performance
        
        Returns:
            numpy.ndarray: Combined feature vector
        """
        try:
            audio, sample_rate = librosa.load(audio_path, duration=duration, sr=sr)
            
            # 1. MFCCs
            mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
            
            # 2. Chroma features
            chroma = librosa.feature.chroma_stft(y=audio, sr=sample_rate)
            
            # 3. Mel spectrogram
            mel = librosa.feature.melspectrogram(y=audio, sr=sample_rate)
            
            # 4. Spectral contrast
            contrast = librosa.feature.spectral_contrast(y=audio, sr=sample_rate)
            
            # 5. Tonnetz (tonal centroid features)
            tonnetz = librosa.feature.tonnetz(y=audio, sr=sample_rate)
            
            # Combine all features
            features = np.vstack([mfccs, chroma, mel, contrast, tonnetz])
            
            # Pad or truncate
            if features.shape[1] < 130:
                features = np.pad(features, ((0, 0), (0, 130 - features.shape[1])), mode='constant')
            else:
                features = features[:, :130]
            
            return features
            
        except Exception as e:
            print(f"Error extracting features: {e}")
            return None
    
    def generate_synthetic_data(self, n_samples=1000):
        """
        Generate synthetic audio features for demonstration
        In production, replace with real audio file loading
        """
        print("Generating synthetic audio features...")
        
        X = []
        y = []
        
        for _ in range(n_samples):
            # Generate synthetic MFCC-like features
            emotion_idx = np.random.randint(0, len(self.emotions))
            
            # Create feature with some emotion-specific patterns
            base_feature = np.random.randn(40, 130) * 0.5
            
            # Add emotion-specific patterns
            if emotion_idx == 2:  # happy - higher frequencies
                base_feature[:20, :] += 1.5
            elif emotion_idx == 3:  # sad - lower frequencies
                base_feature[20:, :] += 1.5
            elif emotion_idx == 4:  # angry - intense variations
                base_feature += np.random.randn(40, 130) * 2
            elif emotion_idx == 5:  # fearful - rapid changes
                base_feature[:, ::2] += 1.0
            
            X.append(base_feature)
            y.append(self.emotions[emotion_idx])
        
        X = np.array(X)
        y = np.array(y)
        
        print(f"Generated {n_samples} samples with {len(self.emotions)} emotion classes")
        print(f"Feature shape: {X[0].shape}")
        
        return X, y
    
    def load_real_dataset(self, dataset_path):
        """
        Load real audio dataset (RAVDESS, TESS, or EMO-DB)
        
        Args:
            dataset_path (str): Path to dataset folder
            
        Returns:
            tuple: (features, labels)
        """
        import os
        import glob
        
        X = []
        y = []
        
        print(f"Loading audio files from {dataset_path}...")
        
        # Get all audio files
        audio_files = glob.glob(os.path.join(dataset_path, "**/*.wav"), recursive=True)
        
        for audio_file in audio_files[:500]:  # Limit for demo
            # Extract features
            features = self.extract_features(audio_file)
            
            if features is not None:
                # Extract emotion from filename (RAVDESS format)
                # Modify based on your dataset structure
                emotion = self._extract_emotion_from_filename(audio_file)
                
                X.append(features)
                y.append(emotion)
        
        X = np.array(X)
        y = np.array(y)
        
        print(f"Loaded {len(X)} audio samples")
        
        return X, y
    
    def _extract_emotion_from_filename(self, filename):
        """
        Extract emotion label from filename
        Customize based on your dataset structure
        """
        # Example for RAVDESS: 03-01-01-01-01-01-01.wav
        # Third field is emotion code
        parts = filename.split('-')
        if len(parts) >= 3:
            emotion_code = int(parts[2])
            emotion_map = {1: 'neutral', 2: 'calm', 3: 'happy', 4: 'sad', 
                          5: 'angry', 6: 'fearful', 7: 'disgust', 8: 'surprised'}
            return emotion_map.get(emotion_code, 'neutral')
        return 'neutral'
    
    def build_cnn_model(self, input_shape, num_classes):
        """
        Build CNN model for emotion recognition
        """
        model = Sequential([
            Conv1D(64, kernel_size=5, padding='same', input_shape=input_shape),
            Activation('relu'),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.2),
            
            Conv1D(128, kernel_size=5, padding='same'),
            Activation('relu'),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.2),
            
            Conv1D(256, kernel_size=5, padding='same'),
            Activation('relu'),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.2),
            
            Flatten(),
            Dense(512, activation='relu'),
            Dropout(0.3),
            Dense(256, activation='relu'),
            Dropout(0.3),
            Dense(num_classes, activation='softmax')
        ])
        
        return model
    
    def build_lstm_model(self, input_shape, num_classes):
        """
        Build LSTM model for emotion recognition
        """
        model = Sequential([
            LSTM(128, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            LSTM(64, return_sequences=True),
            Dropout(0.2),
            LSTM(32),
            Dropout(0.2),
            Dense(256, activation='relu'),
            Dropout(0.3),
            Dense(num_classes, activation='softmax')
        ])
        
        return model
    
    def build_cnn_lstm_model(self, input_shape, num_classes):
        """
        Build hybrid CNN-LSTM model
        """
        model = Sequential([
            Conv1D(64, kernel_size=5, padding='same', input_shape=input_shape),
            Activation('relu'),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.2),
            
            Conv1D(128, kernel_size=5, padding='same'),
            Activation('relu'),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.2),
            
            LSTM(128, return_sequences=True),
            Dropout(0.2),
            LSTM(64),
            Dropout(0.2),
            
            Dense(256, activation='relu'),
            Dropout(0.3),
            Dense(num_classes, activation='softmax')
        ])
        
        return model
    
    def prepare_data(self, X, y):
        """
        Prepare data for training
        """
        print("\nPreparing data...")
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        y_categorical = to_categorical(y_encoded)
        
        # Reshape for CNN/LSTM input
        X_reshaped = X.reshape(X.shape[0], X.shape[1], X.shape[2])
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_reshaped, y_categorical, test_size=0.2, random_state=42, stratify=y_encoded
        )
        
        print(f"Training samples: {X_train.shape[0]}")
        print(f"Testing samples: {X_test.shape[0]}")
        print(f"Input shape: {X_train.shape[1:]}")
        print(f"Number of classes: {y_categorical.shape[1]}")
        
        return X_train, X_test, y_train, y_test
    
    def train(self, X_train, y_train, X_test, y_test, epochs=50, batch_size=32):
        """
        Train the emotion recognition model
        """
        print("\n" + "="*60)
        print(f"TRAINING {self.model_type.upper()} MODEL")
        print("="*60)
        
        # Build model based on type
        input_shape = (X_train.shape[1], X_train.shape[2])
        num_classes = y_train.shape[1]
        
        if self.model_type == 'cnn':
            self.model = self.build_cnn_model(input_shape, num_classes)
        elif self.model_type == 'lstm':
            self.model = self.build_lstm_model(input_shape, num_classes)
        elif self.model_type == 'cnn_lstm':
            self.model = self.build_cnn_lstm_model(input_shape, num_classes)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        # Compile model
        self.model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Print model summary
        print("\nModel Architecture:")
        self.model.summary()
        
        # Callbacks
        early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
        
        # Train model
        print("\nTraining started...")
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop, reduce_lr],
            verbose=1
        )
        
        print("\nTraining completed!")
        
        return self.history
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate model performance
        """
        print("\n" + "="*60)
        print("MODEL EVALUATION")
        print("="*60)
        
        # Predictions
        y_pred = self.model.predict(X_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_test_classes = np.argmax(y_test, axis=1)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test_classes, y_pred_classes)
        
        print(f"\nTest Accuracy: {accuracy:.4f}")
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(
            y_test_classes, y_pred_classes,
            target_names=self.label_encoder.classes_
        ))
        
        # Confusion matrix
        cm = confusion_matrix(y_test_classes, y_pred_classes)
        
        return accuracy, cm, y_pred_classes
    
    def plot_results(self, cm):
        """
        Visualize training results and confusion matrix
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Training History - Accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Train')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_title('Model Accuracy over Epochs')
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3)
        
        # 2. Training History - Loss
        axes[0, 1].plot(self.history.history['loss'], label='Train')
        axes[0, 1].plot(self.history.history['val_loss'], label='Validation')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].set_title('Model Loss over Epochs')
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.3)
        
        # 3. Confusion Matrix
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 0],
                   xticklabels=self.label_encoder.classes_,
                   yticklabels=self.label_encoder.classes_)
        axes[1, 0].set_xlabel('Predicted')
        axes[1, 0].set_ylabel('Actual')
        axes[1, 0].set_title('Confusion Matrix')
        
        # 4. Per-class Accuracy
        per_class_acc = cm.diagonal() / cm.sum(axis=1)
        axes[1, 1].bar(range(len(per_class_acc)), per_class_acc)
        axes[1, 1].set_xlabel('Emotion Class')
        axes[1, 1].set_ylabel('Accuracy')
        axes[1, 1].set_title('Per-Class Accuracy')
        axes[1, 1].set_xticks(range(len(self.label_encoder.classes_)))
        axes[1, 1].set_xticklabels(self.label_encoder.classes_, rotation=45)
        axes[1, 1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('emotion_recognition_results.png', dpi=300, bbox_inches='tight')
        print("\nVisualization saved as 'emotion_recognition_results.png'")
        plt.show()
    
    def predict_emotion(self, audio_path):
        """
        Predict emotion from audio file
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        # Extract features
        features = self.extract_features(audio_path)
        
        if features is None:
            return None
        
        # Reshape for prediction
        features_reshaped = features.reshape(1, features.shape[0], features.shape[1])
        
        # Predict
        prediction = self.model.predict(features_reshaped)
        predicted_class = np.argmax(prediction, axis=1)[0]
        confidence = prediction[0][predicted_class]
        
        emotion = self.label_encoder.inverse_transform([predicted_class])[0]
        
        result = {
            'emotion': emotion,
            'confidence': float(confidence),
            'all_probabilities': {
                self.label_encoder.classes_[i]: float(prediction[0][i])
                for i in range(len(self.label_encoder.classes_))
            }
        }
        
        return result


def main():
    """Main execution function"""
    print("="*70)
    print("EMOTION RECOGNITION FROM SPEECH - CODEALPHA ML INTERNSHIP")
    print("="*70)
    
    # Model types to compare
    model_types = ['cnn', 'lstm', 'cnn_lstm']
    results = {}
    
    for model_type in model_types:
        print(f"\n{'='*70}")
        print(f"Training {model_type.upper()} Model")
        print(f"{'='*70}")
        
        # Initialize model
        model = EmotionRecognitionModel(model_type=model_type)
        
        # Load data (use synthetic for demo, replace with real dataset)
        # For real data: X, y = model.load_real_dataset('path/to/dataset')
        X, y = model.generate_synthetic_data(n_samples=1000)
        
        # Prepare data
        X_train, X_test, y_train, y_test = model.prepare_data(X, y)
        
        # Train model
        history = model.train(X_train, y_train, X_test, y_test, epochs=30, batch_size=32)
        
        # Evaluate
        accuracy, cm, predictions = model.evaluate(X_test, y_test)
        
        # Store results
        results[model_type] = {
            'model': model,
            'accuracy': accuracy,
            'confusion_matrix': cm
        }
        
        # Plot results
        model.plot_results(cm)
    
    # Compare models
    print("\n" + "="*70)
    print("MODEL COMPARISON")
    print("="*70)
    
    for model_type, data in results.items():
        print(f"{model_type.upper():15} - Accuracy: {data['accuracy']:.4f}")
    
    # Find best model
    best_model_type = max(results, key=lambda x: results[x]['accuracy'])
    print(f"\nBest Model: {best_model_type.upper()} with accuracy {results[best_model_type]['accuracy']:.4f}")
    
    print("\n" + "="*70)
    print("TASK COMPLETED SUCCESSFULLY!")
    print("="*70)
    print("\nNote: For production use, replace synthetic data with real audio datasets:")
    print("  - RAVDESS: https://zenodo.org/record/1188976")
    print("  - TESS: https://tspace.library.utoronto.ca/handle/1807/24487")
    print("  - EMO-DB: http://emodb.bilderbar.info/")


if __name__ == "__main__":
    main()
