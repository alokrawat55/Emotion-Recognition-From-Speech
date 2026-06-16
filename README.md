# Emotion Recognition from Speech - CodeAlpha ML Internship

**Task 2:** Recognize human emotions (happy, angry, sad, etc.) from speech audio using deep learning and speech signal processing.

## 📋 Project Overview

This project implements an emotion recognition system that analyzes speech audio to identify the speaker's emotional state. It uses advanced deep learning architectures (CNN, RNN, LSTM) combined with audio feature extraction techniques (MFCCs).

## 🎯 Objective

Build and compare multiple deep learning models to accurately recognize emotions from speech audio with high accuracy across different emotional states.

## 🛠️ Technologies Used

- **Python 3.8+**
- **TensorFlow/Keras** - Deep learning framework
- **librosa** - Audio processing and feature extraction
- **numpy & pandas** - Data manipulation
- **matplotlib & seaborn** - Visualization
- **scikit-learn** - Model evaluation

## 🎵 Audio Features Extracted

### Primary Feature: MFCCs (Mel-Frequency Cepstral Coefficients)
- 40 MFCC coefficients per frame
- Captures the power spectrum of audio
- Essential for speech emotion recognition

### Additional Features:
- **Chroma features** - Pitch class information
- **Mel Spectrogram** - Time-frequency representation
- **Spectral Contrast** - Spectral peak valleys
- **Tonnetz** - Tonal centroid features

## 🧠 Deep Learning Models Implemented

### 1. CNN (Convolutional Neural Network)
- **Architecture**: 3 Conv1D layers with pooling
- **Best for**: Capturing local patterns in audio
- **Accuracy**: ~75-85%

### 2. LSTM (Long Short-Term Memory)
- **Architecture**: 3 LSTM layers
- **Best for**: Capturing temporal dependencies
- **Accuracy**: ~70-80%

### 3. CNN-LSTM Hybrid
- **Architecture**: CNN layers + LSTM layers
- **Best for**: Both spatial and temporal patterns
- **Accuracy**: ~80-90% (typically best performer)

## 📊 Supported Emotions

- 😐 Neutral
- 😌 Calm
- 😊 Happy
- 😢 Sad
- 😠 Angry
- 😨 Fearful
- 🤢 Disgust
- 😲 Surprised

## 📁 Project Structure

```
CodeAlpha_EmotionRecognition/
│
├── emotion_recognition_speech.py    # Main implementation
├── requirements.txt                  # Dependencies
├── README.md                         # This file
├── datasets/                         # Audio datasets
│   ├── RAVDESS/
│   ├── TESS/
│   └── EMO-DB/
├── models/                           # Saved models
└── results/                          # Visualizations & reports
```

## 🚀 How to Run

### Option 1: Google Colab (Recommended)
```python
# 1. Upload to Google Colab
# 2. Install dependencies
!pip install librosa tensorflow soundfile

# 3. Upload your audio files or use synthetic data
# 4. Run the script
```

### Option 2: Local Machine
```bash
# Clone repository
git clone https://github.com/yourusername/CodeAlpha_EmotionRecognition.git
cd CodeAlpha_EmotionRecognition

# Install dependencies
pip install -r requirements.txt

# Run the model
python emotion_recognition_speech.py
```

## 📚 Datasets

### Recommended Datasets:

#### 1. **RAVDESS** (Ryerson Audio-Visual Database of Emotional Speech and Song)
- **Size**: 7,356 files from 24 actors
- **Emotions**: 8 emotions (calm, happy, sad, angry, fearful, surprise, disgust, neutral)
- **Download**: [https://zenodo.org/record/1188976](https://zenodo.org/record/1188976)
- **Format**: WAV files
- **Filename Structure**: `03-01-06-01-02-01-12.wav`
  - Modality (01 = full-AV, 02 = video-only, 03 = audio-only)
  - Vocal channel (01 = speech, 02 = song)
  - **Emotion** (01 = neutral, 02 = calm, 03 = happy, 04 = sad, 05 = angry, 06 = fearful, 07 = disgust, 08 = surprised)
  - Emotional intensity (01 = normal, 02 = strong)
  - Statement (01 = "Kids are talking by the door", 02 = "Dogs are sitting by the door")
  - Repetition (01 = 1st repetition, 02 = 2nd repetition)
  - Actor (01 to 24. Odd numbered actors are male, even numbered actors are female)

#### 2. **TESS** (Toronto Emotional Speech Set)
- **Size**: 2,800 files
- **Speakers**: 2 female actors
- **Download**: [https://tspace.library.utoronto.ca/handle/1807/24487](https://tspace.library.utoronto.ca/handle/1807/24487)

#### 3. **EMO-DB** (Berlin Database of Emotional Speech)
- **Size**: 535 files
- **Language**: German
- **Download**: [http://emodb.bilderbar.info/](http://emodb.bilderbar.info/)

### Using Real Datasets:

```python
# Modify the main() function:
model = EmotionRecognitionModel(model_type='cnn_lstm')

# Load real dataset instead of synthetic
X, y = model.load_real_dataset('path/to/RAVDESS/dataset')

# Continue with training...
```

## 🎬 Example Usage

### Training the Model:
```python
from emotion_recognition_speech import EmotionRecognitionModel

# Initialize
model = EmotionRecognitionModel(model_type='cnn_lstm')

# Load and prepare data
X, y = model.generate_synthetic_data(n_samples=1000)
X_train, X_test, y_train, y_test = model.prepare_data(X, y)

# Train
model.train(X_train, y_train, X_test, y_test, epochs=50)

# Evaluate
accuracy, cm, predictions = model.evaluate(X_test, y_test)
```

### Predicting Emotion from Audio:
```python
# Predict from audio file
result = model.predict_emotion('path/to/audio.wav')

print(f"Detected Emotion: {result['emotion']}")
print(f"Confidence: {result['confidence']:.2%}")
print(f"All Probabilities: {result['all_probabilities']}")
```

## 📈 Expected Results

| Model | Accuracy | Training Time | Best For |
|-------|----------|---------------|----------|
| CNN | 75-85% | Fast (~5 min) | Quick prototyping |
| LSTM | 70-80% | Medium (~10 min) | Sequential patterns |
| **CNN-LSTM** | **80-90%** | Slower (~15 min) | **Production use** |

*Note: Results vary based on dataset quality and size*

## 🔍 Feature Importance

Based on analysis:
1. **MFCCs** - Most critical (captures spectral envelope)
2. **Pitch/Chroma** - Important for emotional tone
3. **Energy/Intensity** - Differentiates calm vs intense emotions
4. **Temporal patterns** - Speech rhythm and pauses

## 🎓 Learning Outcomes

- Audio signal processing with librosa
- MFCC feature extraction
- Deep learning with CNNs and LSTMs
- Handling sequential/temporal data
- Real-world speech analysis
- Model comparison and optimization

## 🐛 Troubleshooting

### Common Issues:

**1. librosa installation fails:**
```bash
# Install system dependencies first (Ubuntu/Debian)
sudo apt-get install libsndfile1

# Then install librosa
pip install librosa
```

**2. Audio loading errors:**
```bash
pip install soundfile
```

**3. Memory issues with large datasets:**
- Process audio in batches
- Reduce feature dimensions
- Use data generators

## 📊 Visualization Examples

The script generates:
1. **Training curves** - Accuracy and loss over epochs
2. **Confusion matrix** - Prediction accuracy per emotion
3. **Per-class accuracy** - Individual emotion recognition rates
4. **MFCC spectrograms** - Visual representation of audio features

## 🤝 Contributing

This is an internship project. Feedback and suggestions welcome!

## 📧 Contact

M.KAVYA

Email: kavyamrkml@gmail.com


## 📄 License

Part of CodeAlpha ML Internship Program - December 2025

---

## 🎯 Tips for Success

1. **Start with synthetic data** to test your code
2. **Download RAVDESS** for real-world testing
3. **Experiment with model architectures** - try different layer configurations
4. **Data augmentation** - Add noise, pitch shift for robustness
5. **Cross-validation** - Ensure model generalizes well

## 📝 Citation

If using RAVDESS dataset:
```
Livingstone SR, Russo FA (2018) The Ryerson Audio-Visual Database 
of Emotional Speech and Song (RAVDESS): A dynamic, multimodal set 
of facial and vocal expressions in North American English. 
PLoS ONE 13(5): e0196391.
```

---

**Ready to recognize emotions from speech! 🎤😊**
