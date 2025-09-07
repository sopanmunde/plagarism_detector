# 📄 Plagiarism Detection using Machine Learning

## 📌 Project Overview
This project demonstrates a **Plagiarism Detection System** using **Machine Learning**.  
The system leverages **TF-IDF (Term Frequency – Inverse Document Frequency)** for feature extraction and an **SVM (Support Vector Machine)** classifier to detect similarities between text documents.  

The notebook walks through the full pipeline:
- Data preprocessing  
- Feature extraction (TF-IDF)  
- Training an SVM model  
- Saving the model and vectorizer with `pickle`  
- Testing predictions on new text samples  

---

## ⚙️ Technologies Used
- **Python 3**  
- **Jupyter Notebook**  
- **Scikit-learn** (SVM, TF-IDF Vectorizer)  
- **Pickle** (for model saving/loading)  
- **Pandas / Numpy** (for data handling)  

---

## 📂 Files
- `plagarisum_detection.ipynb` → Main notebook containing code for training, testing, and saving the model.  
- `svm_model.pkl` → Saved trained SVM model.  
- `tfidf_vectorizer.pkl` → Saved TF-IDF vectorizer.  

---

## 🚀 How to Run
1. Clone or download this repository.  
2. Install required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *(If requirements.txt not present, install `scikit-learn`, `numpy`, `pandas`, `jupyter`.)*
3. Open the notebook:
   ```bash
   jupyter notebook plagarisum_detection.ipynb
   ```
4. Run all cells to train the model and generate predictions.  

---

## 🧪 Example Usage
```python
import pickle

# Load model and vectorizer
model = pickle.load(open("svm_model.pkl", "rb"))
vectorizer = pickle.load(open("tfidf_vectorizer.pkl", "rb"))

# Test on new text
sample_text = ["This is an example document for testing plagiarism"]
X = vectorizer.transform(sample_text)
prediction = model.predict(X)

print("Prediction:", prediction)
```

---

## 📈 Future Improvements
- Expand dataset for better generalization.  
- Try deep learning models (e.g., LSTM, BERT) for semantic plagiarism detection.  
- Build a web-based UI with Flask/Streamlit.  

---
