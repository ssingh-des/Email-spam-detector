# Spam Detection Model

This project implements a machine learning model to classify SMS messages as "Spam" or "Ham" (not spam) using Natural Language Processing (NLP) techniques.

## Project Structure

```text
C:\Users\amitk\Documents\project2\
├── model.py            # Main script for training, evaluation, and testing
├── model.pkl           # Trained Multinomial Naive Bayes model
├── vectorizer.pkl      # Saved TF-IDF vectorizer
├── requirements.txt    # Project dependencies
├── spam.csv            # Dataset (copy)
└── data/
    ├── spam.csv        # Primary dataset
    ├── model_metadata.json # Model metadata (samples, mapping)
    └── spam_model.joblib   # Alternative model format
```

## Features

- **Data Preprocessing**: Handles encoding issues, removes duplicates, and cleans null values.
- **TF-IDF Vectorization**: Converts text messages into numerical features using the Term Frequency-Inverse Document Frequency method.
- **Multinomial Naive Bayes**: A robust classifier for text-based classification tasks.
- **Interactive Testing**: Includes a CLI interface to test custom messages in real-time.

## Installation

To set up the project, ensure you have Python installed, then install the required dependencies:

```bash
pip install -r requirements.txt
```

*Note: The core dependencies are `pandas` and `scikit-learn`.*

## Usage

### Training and Evaluation

Run the main script to train the model and see evaluation metrics:

```bash
python model.py
```

This script will:
1. Load and clean the data from `data/spam.csv`.
2. Perform a Train/Test split (80/20).
3. Train the Multinomial Naive Bayes model.
4. Print Accuracy and a Classification Report.
5. Save the trained model and vectorizer to `.pkl` files.

### Testing Custom Messages

After the training and automated testing phase, the script enters an interactive mode. You can type any message to see if the model classifies it as **SPAM** or **HAM**. Type `exit` to quit.

## Model Performance

Based on the initial run, the model achieves high accuracy on the SMS Spam Collection dataset. Detailed metrics (Precision, Recall, F1-Score) are provided in the classification report output during execution.

## License

This project is for educational purposes. The dataset used is the SMS Spam Collection.
