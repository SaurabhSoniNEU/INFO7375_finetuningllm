# Stack Overflow Question Quality Predictor

## Project Overview
A fine-tuned DeBERTa-v3 model that classifies Stack Overflow questions into quality categories with 84% accuracy, representing a 16% improvement over the TF-IDF baseline.

## Performance Metrics
| Model | Test Accuracy | F1-Score | Training Time |
|-------|--------------|----------|---------------|
| TF-IDF + Logistic Regression | 68.0% | 0.67 | 1 min |
| BERT (bert-base-uncased) | 78.6% | 0.78 | 15 min |
| **DeBERTa-v3 (Final Model)** | **84.0%** | **0.84** | 3 hours |

## Project Structure
```
FineTuningLLM/
├── fine_tuning_llm.ipynb      # Main notebook with complete analysis
├── app.py                      # Streamlit inference interface
├── logs/                       # Training logs
├── best_bert_model.pt         # BERT model checkpoint
├── best_improved_model.pt     # DeBERTa model checkpoint
├── train.csv                   # Training data (45,000 samples)
├── test.csv                   # Testing data (15,000 samples)
├── valid.csv                   # Validation data (15,000 samples)
├── data_cleaner.pkl           # Preprocessing pipeline
├── tfidf_vectorizer.pkl       # Baseline model vectorizer
├── error_analysis.csv         # Misclassified examples analysis
├── confusion_matrix.png       # Model performance visualization
├── model_comparison.png       # Comparative analysis chart
├── hyperparameter_*.csv/png   # Hyperparameter optimization results
├── test_results.json          # Final test set evaluation
└── project_info.json          # Project metadata
```

## Dataset
- **Source**: Stack Overflow Questions
- **Training**: 10,000 samples (from 45,000 available)
- **Validation**: 2,000 samples
- **Test**: 3,000 samples (held-out)
- **Classes**: 
  - HQ (High Quality)
  - LQ_EDIT (Low Quality - Needs Editing)
  - LQ_CLOSE (Low Quality - Should be Closed)

## Key Features
- **Data Cleaning Pipeline**: Handles HTML tags, preserves code blocks, removes noise
- **Feature Engineering**: Extracts 10+ quality indicators including code presence, error mentions, "what I tried" sections
- **Model Architecture**: DeBERTa-v3-base with custom classification head
- **Hyperparameter Optimization**: Tested 3 configurations with systematic comparison

## Installation & Setup

### Requirements
```bash
pip install torch transformers pandas numpy scikit-learn matplotlib seaborn beautifulsoup4 streamlit
```

### Quick Start
1. Clone the repository
2. Install dependencies
3. Run the Streamlit app:
```bash
streamlit run app.py
```

## Usage

### Running the Notebook
Open `fine_tuning_llm.ipynb` in Jupyter to see the complete analysis pipeline.

### Using the Inference Interface
```python
python app.py
# Opens browser at http://localhost:8501
```

### Loading the Model
```python
import torch
from transformers import AutoTokenizer

# Load model
model = torch.load('best_improved_model.pt')
tokenizer = AutoTokenizer.from_pretrained('microsoft/deberta-v3-base')

# Make predictions
def predict(title, body):
    text = title + ' [SEP] ' + body
    inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=256)
    outputs = model(**inputs)
    return torch.argmax(outputs.logits, dim=1).item()
```

## Key Findings
1. **Questions with code blocks are 2x more likely to be high quality**
2. **Optimal post length: 150-300 words**
3. **DeBERTa's disentangled attention mechanism significantly improves classification**
4. **Most errors occur in medium-length posts (50-200 words) without code**
5. **"What I tried" sections are strong quality indicators**

## Model Selection Justification
DeBERTa-v3 was chosen over alternatives because:
- **vs BERT**: Disentangled attention improves understanding of technical content (+5.4% accuracy)
- **vs RoBERTa**: Better position encoding for code snippets
- **vs DistilBERT**: Higher accuracy worth the additional training time for this use case

## Results Visualization
- `model_comparison.png`: Accuracy comparison across all models
- `confusion_matrix.png`: Detailed classification performance
- `hyperparameter_comparison.png`: Impact of different configurations

## Future Improvements
1. Ensemble methods combining DeBERTa with RoBERTa
2. Active learning on misclassified examples
3. Domain-specific pre-training on Stack Overflow data
4. Attention visualization to understand decision factors

## Author
Saurabh Soni

## License
MIT

## Acknowledgments
- Dataset: Stack Overflow
- Base Model: Microsoft DeBERTa-v3
- Framework: Hugging Face Transformers