# 🎫 AI Support Ticket Classifier

> Automatically classify IT service tickets and predict **priority levels** for customer support tickets using NLP and Machine Learning — built end-to-end in Python.

---

## 📌 Project Overview

This project builds a **complete machine learning pipeline** from raw support tickets to a live, deployable classifier. It covers:


- 🏷️ **IT Ticket Classification** — 8 categories (Hardware, HR Support, Access, Storage, etc.)
- 🚨 **Priority Prediction** — High / Medium / Low for customer support tickets
- 🧹 **NLTK Preprocessing Pipeline**  TF-IDF
- 🤖 **Logistic Regression model trained and benchmarked** 
- 📊 **Executive Dashboard** with crosstab, bar plot
- 💾 **Exported models** (pickle) + downloadable ZIP of all outputs

**Built for:** Future Interns — Machine Learning Task 2 (2026)

---

##  📁 Repository Structure
```
1. FUTURE_ML_02_Support_Ticket_Classification.ipynb  - Main Notebook
2. app.py                                            - Streamlit app
3. 01_eda_overview.png                               - EDA
4. README.md                                         - This file
5. Output_1.png                                      - High Priority output
6. Output_2.png                                      - Medium Priority output
7. Output_3.png                                      - Low Priority output
8. support_ticket_model.pkl                          - Model Saved
9. tfidf_vectorizer.pkl                              - MOdel Saved
10. Requirements.txt                                 - Required 
```

---

## 🗃️ Datasets

**all_tickets_processed_improved_v3** -[Kaggle Link](https://www.kaggle.com/datasets/adisongoh/it-service-ticket-classification-dataset?utm_source=chatgpt.com)

- 47,837 transactions
- Features: "Document": ticket text/content
            "Topic_group": ticket category


---

**IT Ticket Categories (8):**
Hardware · HR Support · Access · Miscellaneous · Storage · Purchase · Internal Project · Administrative Rights

**Priority Levels (3):**
🔴 High · 🟡 Medium · 🟢 Low *(Critical merged into High)*

---

## 🔧 Tech Stack

| Layer | Library / Tool |
|---|---|
| Language | Python 3.10 |
| NLP | Cleaned text |
| Features | `TfidfVectorizer`  |
| Models | LogisticRegression |
| Evaluation | classification_report, accuracy_score |
| Visualization | matplotlib, seaborn |
| Environment | VS Code / Google Colab |
| App | Streamlit App |
| Export | pickle |

---

---

## 📦 Requirements

```
numpy
pandas
matplotlib
seaborn
scikit-learn
nltk

```

## 🚀 How to Run

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/FUTURE_ML_01

# 2. Install dependencies
pip install numpy pandas matplotlib seaborn scikit-learn in command prompt

# 3. Launch notebook
Run notebook FUTURE_ML_01_Sales_Forecasting.ipynb

# 4. run python file 
Run streamlit app.py

# 5. (Optional) Download Superstore dataset from Kaggle and place in same folder
```

---

## 📜 License
This project was completed as part of the **Future Interns ML Internship Program**.

---
*Future Interns Machine Learning Track*
