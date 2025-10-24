import streamlit as st
import torch
import torch.nn as nn
import pickle
import pandas as pd
from transformers import AutoTokenizer, AutoModel
import re
from bs4 import BeautifulSoup

# MUST DEFINE THE CLEANER CLASS BEFORE LOADING PICKLE
class StackOverflowDataCleaner:
    def __init__(self):
        self.stats = {
            'total_posts': 0,
            'posts_with_code': 0,
            'posts_with_links': 0,
            'avg_tags': 0
        }
    
    def clean_title(self, title):
        """Clean question titles"""
        if pd.isna(title):
            return ""
        
        title = re.sub(r'[\?\!]{2,}', '?', str(title))
        title = re.sub(r'\.{3,}', '...', str(title))
        
        noise_phrases = [
            'HELP', 'URGENT', 'ASAP', 'PLZ', 'PLEASE HELP',
            'need help', 'Help me', 'stuck'
        ]
        for phrase in noise_phrases:
            title = re.sub(rf'\b{phrase}\b', '', title, flags=re.IGNORECASE)
        
        title = ' '.join(title.split())
        return title.strip()
    
    def clean_body(self, body):
        """Clean post body"""
        if pd.isna(body):
            return ""
        
        soup = BeautifulSoup(str(body), 'html.parser')
        
        code_blocks = []
        code_elements = soup.find_all(['code', 'pre'])
        
        for i, code_elem in enumerate(code_elements):
            code_text = code_elem.get_text()
            code_blocks.append(code_text)
            code_elem.string = f"[CODE_BLOCK_{i}]"
        
        text = soup.get_text()
        
        text = re.sub(r'EDIT\s*\d*:?', '[EDIT]', text, flags=re.IGNORECASE)
        text = re.sub(r'UPDATE\s*\d*:?', '[UPDATE]', text, flags=re.IGNORECASE)
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r' {2,}', ' ', text)
        
        for i, code in enumerate(code_blocks):
            placeholder = f"[CODE_BLOCK_{i}]"
            code = code.strip()
            if code:
                formatted_code = f"\n```\n{code}\n```\n"
                text = text.replace(placeholder, formatted_code)
            else:
                text = text.replace(placeholder, '')
        
        return text.strip()
    
    def clean_dataset(self, df):
        # Not needed for app, but including for completeness
        pass
    
    def parse_tags(self, tags):
        # Not needed for app
        return []
    
    def extract_features(self, df):
        # Not needed for app
        return pd.DataFrame()

# Define the model class
class SimpleTransformerClassifier(nn.Module):
    def __init__(self, model_name, num_classes=3):
        super(SimpleTransformerClassifier, self).__init__()
        self.transformer = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.3)
        hidden_size = self.transformer.config.hidden_size
        self.classifier = nn.Linear(hidden_size, num_classes)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.transformer(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.last_hidden_state.mean(dim=1)
        output = self.dropout(pooled_output)
        return self.classifier(output)

# Prediction function
def predict_question_quality(title, body, model, tokenizer, cleaner):
    """Predict the quality of a Stack Overflow question"""
    
    # Clean inputs
    title_cleaned = cleaner.clean_title(title)
    body_cleaned = cleaner.clean_body(body)
    
    # Combine
    text = title_cleaned + ' [SEP] ' + body_cleaned
    text = text[:512]
    
    # Tokenize
    encoding = tokenizer(
        text,
        truncation=True,
        padding='max_length',
        max_length=256,
        return_tensors='pt'
    )
    
    # Predict
    model.eval()
    with torch.no_grad():
        outputs = model(encoding['input_ids'], encoding['attention_mask'])
        probabilities = torch.softmax(outputs, dim=1)
        predicted_class = torch.argmax(outputs, dim=1).item()
    
    # Map to label
    label_map = {0: 'LQ_CLOSE', 1: 'LQ_EDIT', 2: 'HQ'}
    quality = label_map[predicted_class]
    
    # Get confidence scores
    probs = probabilities.squeeze().tolist()
    confidence = {
        'LQ_CLOSE': probs[0],
        'LQ_EDIT': probs[1],
        'HQ': probs[2]
    }
    
    return quality, confidence

# Streamlit UI
st.set_page_config(page_title="SO Quality Predictor", page_icon="🎯")
st.title("🎯 Stack Overflow Question Quality Predictor")
st.markdown("**Model:** DeBERTa-v3 | **Test Accuracy:** 86.9%")

# Load models
@st.cache_resource
def load_models():
    with st.spinner("Loading models... (this may take 1-2 minutes)"):
        try:
            # Load cleaner
            with open('data_cleaner.pkl', 'rb') as f:
                cleaner = pickle.load(f)
            
            # Load tokenizer
            tokenizer = AutoTokenizer.from_pretrained('microsoft/deberta-v3-base')
            
            # Load model
            model = SimpleTransformerClassifier('microsoft/deberta-v3-base', num_classes=3)
            model.load_state_dict(torch.load('best_improved_model.pt', map_location='cpu'))
            model.eval()
            
            return cleaner, tokenizer, model
        except Exception as e:
            st.error(f"Failed to load: {str(e)}")
            raise e

try:
    cleaner, tokenizer, model = load_models()
    st.success("✅ Models loaded successfully!")
except Exception as e:
    st.error(f"Error: {str(e)}")
    st.info("Using new cleaner instance instead...")
    cleaner = StackOverflowDataCleaner()
    tokenizer = AutoTokenizer.from_pretrained('microsoft/deberta-v3-base')
    model = SimpleTransformerClassifier('microsoft/deberta-v3-base', num_classes=3)
    model.load_state_dict(torch.load('best_improved_model.pt', map_location='cpu'))
    model.eval()

# Input section
st.markdown("---")
title = st.text_input("📝 Question Title:", 
                     placeholder="e.g., How to sort a list in Python?")

body = st.text_area("📄 Question Body (HTML supported):", 
                   height=200,
                   placeholder="<p>I have a list [3,1,2] and want to sort it...</p>")

# Predict button
if st.button("🔍 Analyze Quality", type="primary", use_container_width=True):
    if title and body:
        with st.spinner("Analyzing..."):
            try:
                prediction, confidence = predict_question_quality(
                    title, body, model, tokenizer, cleaner
                )
                
                # Results
                st.markdown("---")
                st.markdown("### Results")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    color = {"HQ": "🟢", "LQ_EDIT": "🟡", "LQ_CLOSE": "🔴"}
                    st.metric("Prediction", f"{color[prediction]} {prediction}")
                
                with col2:
                    max_conf = max(confidence.values())
                    st.metric("Confidence", f"{max_conf:.1%}")
                
                with col3:
                    st.metric("Model", "DeBERTa-v3")
                
                # Show confidence distribution
                st.markdown("### Confidence Distribution")
                st.bar_chart(confidence)
                
                # Recommendations
                st.markdown("### Recommendation")
                if prediction == 'HQ':
                    st.success("✅ Great question! Ready to post on Stack Overflow.")
                elif prediction == 'LQ_EDIT':
                    st.warning("⚠️ Needs improvement. Add code examples and error messages.")
                else:
                    st.error("❌ Too vague. Provide specific details and show what you tried.")
                    
            except Exception as e:
                st.error(f"Prediction error: {str(e)}")
    else:
        st.warning("Please enter both title and body")

# Sidebar
with st.sidebar:
    st.markdown("## Model Stats")
    st.metric("Test Accuracy", "86.9%")
    st.metric("Baseline", "68.0%") 
    st.metric("Improvement", "+18.9%")