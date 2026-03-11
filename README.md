# 🎓 UniBot — University FAQ Chatbot
### CodeAlpha AI Internship | Task 2

An AI-powered FAQ chatbot for university students built with **Streamlit**, **NLTK**, and **cosine similarity** matching. Students can ask natural language questions and get instant, accurate answers from a curated FAQ database.

---

## ✨ Features
- 🤖 Natural language question matching using NLP
- 📚 30+ university FAQs across 8 categories
- 🧠 TF-IDF vectorization + cosine similarity for intelligent matching
- 💬 Clean real-time chat interface with confidence scores
- ⌨️ Press Enter or click Send to submit questions
- 💡 Quick question chips for instant answers
- 🔄 Clear chat functionality
- 🛡️ Fallback response for unrecognized questions

---

## 📚 FAQ Categories Covered
| Category | Topics |
|----------|--------|
| 🎓 Admissions | Application process, requirements, deadlines |
| 📋 Registration | Course enrollment, add/drop, credit limits |
| 💰 Tuition & Fees | Payment, scholarships, deadlines |
| 📝 Academic | Grading, attendance, appeals, leave |
| 📖 Exams | Schedules, missed exams, requirements |
| 📚 Library | Access, borrowing limits, e-resources |
| 🖥️ IT & Portal | Password reset, Wi-Fi, portal access |
| 🎉 Graduation | Application, ceremonies, transcripts |

---

## 🛠️ Tech Stack
| Tool | Purpose |
|------|---------|
| `Streamlit` | Web UI & chat interface |
| `NLTK` | Text preprocessing (tokenization, lemmatization) |
| `scikit-learn` | TF-IDF vectorization + cosine similarity |
| `Python 3.8+` | Core language |

---

## 🧠 How It Works
1. User types a question in natural language
2. NLTK preprocesses the text — lowercasing, punctuation removal, stopword filtering, lemmatization
3. TF-IDF vectorizer converts all questions into numerical vectors
4. Cosine similarity finds the closest matching FAQ question
5. The corresponding answer is returned with a confidence score

---

## 🚀 How to Run

### Step 1 — Clone the repository
```bash
git clone https://github.com/fsafva13-coder/CodeAlpha_FAQChatbot
cd CodeAlpha_FAQChatbot
```

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — Run the app
```bash
streamlit run app.py
```

### Step 4 — Open in browser
```
http://localhost:8501
```

---

## 📁 Project Structure
```
CodeAlpha_FAQChatbot/
│
├── app.py              # Main Streamlit chatbot application
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
```

---

## 🖼️ Screenshots
<img width="1919" height="966" alt="Screenshot 2026-03-11 071357" src="https://github.com/user-attachments/assets/104d5807-d513-448f-8d81-d18e49a0b2ec" />
<img width="1919" height="970" alt="Screenshot 2026-03-11 071448" src="https://github.com/user-attachments/assets/91cce48a-7efe-450d-825c-d6ef5343e1eb" />

---

## 🔗 Project Links
📂 GitHub: [CodeAlpha_FAQChatbot](https://github.com/fsafva13-coder/CodeAlpha_FAQChatbot)

🌐 Live Demo: [Click to Open App](https://codealphafaqchatbot.streamlit.app/)

---

## 👤 Author
**Fathima Safva** — CodeAlpha AI Intern
GitHub: [@fsafva13-coder](https://github.com/fsafva13-coder)
LinkedIn: [Fathima Safva](https://linkedin.com/in/fathima-safva-578294315)

---

## 📄 License
This project is built as part of the **CodeAlpha AI Internship Program**.
Website: [www.codealpha.tech](http://www.codealpha.tech)
