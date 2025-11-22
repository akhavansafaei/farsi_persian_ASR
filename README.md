# Persian/Farsi Automatic Speech Recognition (ASR) Project

A comprehensive machine learning project for Persian (Farsi) speech recognition, gender classification, and speaker clustering using deep learning and traditional ML techniques.

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Features](#features)
- [Technologies Used](#technologies-used)
- [Installation](#installation)
- [Usage](#usage)
  - [1. ASR Implementation](#1-asr-implementation)
  - [2. Gender Classification](#2-gender-classification)
  - [3. Speaker Clustering](#3-speaker-clustering)
- [Dataset](#dataset)
- [Results](#results)
- [References](#references)

## Overview

This project implements a complete pipeline for Persian/Farsi speech processing, including:

1. **Automatic Speech Recognition (ASR)**: Fine-tuning Facebook's Wav2Vec2-XLSR-53 model for Persian speech-to-text
2. **Gender Classification**: Machine learning models to classify speaker gender from audio features
3. **Speaker Clustering**: Unsupervised clustering to group similar speakers

## Project Structure

```
farsi_persian_ASR/
├── ASR Implementation-20240114/
│   ├── Preprocessing.ipynb       # Data preprocessing and text cleaning
│   ├── Training.ipynb            # Wav2Vec2 model training
│   ├── Evaluation.ipynb          # Model evaluation and testing
│   └── transcripts.csv           # Training transcripts
├── codes/
│   ├── ASR/
│   │   ├── Preprocessing (1).ipynb
│   │   └── Training (1).ipynb
│   ├── Cleaning_and_feature_extraction.ipynb  # Audio feature extraction
│   ├── Classification.ipynb      # Gender classification models
│   ├── Clustering.ipynb          # K-means and hierarchical clustering
│   ├── all at once.ipynb         # Combined pipeline
│   └── speech_ml (1).ipynb       # Additional ML experiments
├── Book1 (1).xlsx                # Dataset metadata
├── transcripts.csv               # Transcript data
└── README.md
```

## Features

### 1. Automatic Speech Recognition (ASR)

- Fine-tuned Wav2Vec2-XLSR-53 model for Persian language
- Custom Persian text preprocessing and normalization
- Character mapping to standardize different Unicode representations
- Vocabulary generation for CTC (Connectionist Temporal Classification)
- Audio preprocessing: mono conversion, 16kHz resampling
- Word Error Rate (WER) evaluation metric

### 2. Audio Feature Extraction

Extracts comprehensive audio features for classification and clustering:

- **MFCC (Mel-Frequency Cepstral Coefficients)**: 13 coefficients
- **Chroma Features**: 12 pitch class features
- **Spectral Contrast**: 7 spectral contrast features
- **Tonnetz**: 6 tonal centroid features

### 3. Gender Classification

Multiple machine learning approaches tested:

- **Baseline**: Logistic Regression
- **Advanced Models**:
  - Support Vector Machines (SVM)
  - Random Forest
  - XGBoost
- **Data Balancing Techniques**:
  - SMOTE (Synthetic Minority Over-sampling)
  - Random Under-sampling
  - Random Over-sampling
- **Preprocessing**: StandardScaler normalization, PCA dimensionality reduction
- **Evaluation Metrics**: Accuracy, Recall, F1-Score, ROC-AUC

### 4. Speaker Clustering

- **K-means Clustering**: Tested with k ranging from 2 to 200
- **Hierarchical Clustering**: Agglomerative clustering with Ward linkage
- **Optimal Cluster Selection**:
  - Elbow method
  - Silhouette analysis
  - KElbowVisualizer
- **Visualization**: 2D and 3D PCA projections

## Technologies Used

- **Deep Learning**:
  - Transformers (Hugging Face)
  - Wav2Vec2 (facebook/wav2vec2-large-xlsr-53)
  - PyTorch
- **Machine Learning**:
  - scikit-learn
  - XGBoost
  - imbalanced-learn
- **Audio Processing**:
  - librosa
  - soundfile
- **Data Processing**:
  - pandas
  - numpy
- **Evaluation**:
  - evaluate (Hugging Face)
  - jiwer (WER calculation)
- **Visualization**:
  - matplotlib
  - seaborn
  - yellowbrick

## Installation

### Requirements

```bash
pip install datasets==2.10.0
pip install transformers[torch]
pip install librosa
pip install scikit-learn
pip install xgboost
pip install imbalanced-learn
pip install evaluate
pip install jiwer
pip install matplotlib seaborn
pip install yellowbrick
pip install pandas numpy
```

### For Google Colab

The notebooks are designed to run on Google Colab with GPU support for training.

```python
from google.colab import drive
drive.mount('/content/drive/')
```

## Usage

### 1. ASR Implementation

#### Step 1: Preprocessing

Run `ASR Implementation-20240114/Preprocessing.ipynb`:

1. **Load dataset**: CSV file with voice filenames and transcripts
2. **Persian text preprocessing**:
   - Map different Unicode characters to standard forms
   - Remove special characters, diacritics, and non-Persian text
   - Replace spaces with `|` for better visibility
3. **Audio preprocessing**:
   - Load audio files with librosa
   - Convert to mono and resample to 16kHz
   - Extract input values using Wav2Vec2 processor
4. **Generate vocabulary**: Save vocab.json for tokenizer
5. **Train/test split**: 80/20 split
6. **Save preprocessed dataset** to disk

#### Step 2: Training

Run `ASR Implementation-20240114/Training.ipynb`:

1. **Load preprocessed dataset**
2. **Initialize Wav2Vec2ForCTC** from pre-trained weights
3. **Configure training arguments**:
   - Batch size: 1 (to prevent GPU OOM)
   - Gradient accumulation: 10 steps
   - Epochs: 4
   - Learning rate: 3e-4
   - FP16 precision training
4. **Train model** with WER evaluation
5. **Save model weights**

**Training Parameters:**
- Pre-trained model: `facebook/wav2vec2-large-xlsr-53`
- Attention dropout: 0.1
- Hidden dropout: 0.1
- Feature projection dropout: 0.0
- Mask time probability: 0.05
- Layer dropout: 0.1

#### Step 3: Evaluation

Run `ASR Implementation-20240114/Evaluation.ipynb`:

1. **Load trained model** and test dataset
2. **Run inference** on random test samples
3. **Compare predictions** with reference transcripts
4. **Display audio** with predicted and actual text
5. **Analyze results** by gender, accent, and tone

### 2. Gender Classification

Run `codes/Classification.ipynb`:

1. **Load extracted features** from `data_ft_extracted.csv`
2. **Feature selection**: MFCC, Chroma, Spectral Contrast
3. **Data preprocessing**:
   - Handle class imbalance (male: 4720, female: 1322)
   - Apply SMOTE, undersampling, or oversampling
   - Normalize features with StandardScaler
4. **Train models**:
   - Logistic Regression (baseline)
   - SVM with RBF kernel
   - Random Forest
   - XGBoost
5. **Evaluate** with ROC curves, confusion matrices
6. **Optional PCA** for dimensionality reduction

**Best Results:**
- SVM with normalized features on SMOTE dataset
- High accuracy and F1-scores across balanced datasets

### 3. Speaker Clustering

Run `codes/Clustering.ipynb`:

1. **Load audio features**
2. **Standardize features** with StandardScaler
3. **Determine optimal k**:
   - Plot elbow curve (inertia/SSE)
   - Plot silhouette scores
   - Use KElbowVisualizer
4. **Apply clustering**:
   - K-means with various k values (2, 13, 112, 132, 150)
   - Hierarchical clustering (k=2, 13, 132, 149)
5. **Visualize results**:
   - 2D PCA projection
   - 3D PCA projection

**Findings:**
- K=2: Clear gender separation
- K=13-150: Speaker identity clusters
- Hierarchical clustering shows similar patterns to K-means

## Dataset

The dataset contains Persian/Farsi speech samples with the following metadata:

- **voice_filename**: Audio file name (voice_1.mp3, voice_2.mp3, ...)
- **transcript**: Persian text transcription
- **accent**: فارسی (Persian)
- **gender**: male/female
- **tone**: normal/question

### Dataset Statistics

- **Total samples**: ~6,042 audio files
- **Train/Test split**: 4,611 / 1,153 (after filtering)
- **Max audio length**: 15 seconds (longer samples filtered)
- **Gender distribution**: Imbalanced (majority male)

### Audio Specifications

- **Sample rate**: 16 kHz
- **Channels**: Mono
- **Format**: MP3 (converted to waveform)

## Results

### ASR Performance

- Trained for 4 epochs on ~4,600 samples
- Evaluated using Word Error Rate (WER)
- Model successfully transcribes Persian speech with proper handling of:
  - Different accents
  - Question vs. normal tone
  - Male and female voices

### Gender Classification Performance

Best performing configurations:

1. **SVM on SMOTE dataset** (normalized):
   - High accuracy and recall
   - Balanced precision for both classes
   - ROC-AUC close to 1.0

2. **Random Forest on normalized data**:
   - Robust performance
   - Good generalization

3. **Normalization Impact**:
   - StandardScaler normalization significantly improves SVM performance
   - PCA on normalized data maintains good results with fewer dimensions

### Speaker Clustering Results

- **K=2**: Successfully separates male/female speakers
- **K=13**: Groups speakers with similar vocal characteristics
- **K=112-150**: Potential individual speaker identification
- **Silhouette scores** peak around k=132-150
- **Hierarchical clustering** confirms K-means findings

## References

### Academic Papers & Tutorials

1. [Fine-tuning XLS-R for Multi-Lingual ASR with 🤗 Transformers](https://huggingface.co/blog/fine-tune-xlsr-wav2vec2)
2. [Fine_Tune_XLSR_Wav2Vec2_on_Persian_ShEMO](https://github.com/m3hrdadfi/notebooks/blob/main/Fine_Tune_XLSR_Wav2Vec2_on_Persian_ShEMO_ASR_with_%F0%9F%A4%97_Transformers_ipynb.ipynb)

### Models

- **Wav2Vec2-XLSR-53**: [facebook/wav2vec2-large-xlsr-53](https://huggingface.co/facebook/wav2vec2-large-xlsr-53)
  - Pre-trained on 56 languages
  - 300M+ hours of speech data
  - XLSR: Cross-Lingual Speech Representations

### Key Libraries

- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [Hugging Face Datasets](https://github.com/huggingface/datasets)
- [librosa](https://librosa.org/)
- [scikit-learn](https://scikit-learn.org/)
- [imbalanced-learn](https://imbalanced-learn.org/)

## License

This project is for educational and research purposes.

## Acknowledgments

- Facebook AI Research for the Wav2Vec2 model
- Hugging Face for the Transformers library
- Contributors to the Persian ASR community
- Google Colab for providing free GPU resources

## Contributing

Contributions are welcome! Areas for improvement:

1. Expand dataset with more diverse speakers and accents
2. Experiment with newer models (Wav2Vec2-BERT, Whisper)
3. Implement real-time transcription
4. Add support for other Persian dialects
5. Optimize model for mobile deployment
6. Improve WER on challenging samples (background noise, multiple speakers)

## Contact

For questions or collaboration, please open an issue in the repository.
