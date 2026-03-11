"""
FAQ CHATBOT — CodeAlpha Task 2
University Student FAQ Bot
"""

import streamlit as st
import nltk, string, time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt_tab', quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

st.set_page_config(page_title="UniBot", page_icon="🎓", layout="centered")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,400;0,500;1,400&family=Jost:wght@300;400;500&display=swap');

*, html, body, [class*="css"] {
    font-family: 'Jost', sans-serif;
}

.stApp {
    background: #16120e;
    color: #e2d9cc;
}

/* remove default streamlit padding */
.block-container { padding-top: 2rem !important; padding-bottom: 2rem !important; }

/* ── HEADER ── */
.hdr { text-align: center; padding: 2rem 0 0.5rem; }
.hdr-title {
    font-family: 'Cormorant Garamond', serif;
    font-size: 2.6rem;
    font-weight: 400;
    color: #e2d9cc;
    letter-spacing: 6px;
    margin: 0;
}
.hdr-accent { color: #c9a96e; }
.hdr-sub {
    font-size: 0.68rem;
    letter-spacing: 4px;
    text-transform: uppercase;
    color: #5a5046;
    margin-top: 0.3rem;
}

/* ── DIVIDER ── */
.divider {
    border: none;
    border-top: 1px solid #2a2318;
    margin: 1.2rem 0;
}

/* ── CHIPS SECTION ── */
.chips-label {
    font-size: 0.65rem;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #5a5046;
    margin-bottom: 0.8rem;
    text-align: center;
}
.chips-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    justify-content: center;
    margin-bottom: 0.5rem;
}
.chip {
    display: inline-block;
    background: #1e1810;
    border: 1px solid #332b1f;
    color: #a89070;
    font-family: 'Jost', sans-serif;
    font-size: 0.75rem;
    font-weight: 400;
    padding: 0.4rem 1rem;
    border-radius: 999px;
    cursor: pointer;
    letter-spacing: 0.3px;
    transition: all 0.2s ease;
    text-decoration: none;
}
.chip:hover {
    border-color: #c9a96e;
    color: #c9a96e;
    background: rgba(201,169,110,0.07);
}

/* ── REAL CHIP BUTTONS (hidden, triggered by form) ── */
.chip-btn-row { display: flex; flex-wrap: wrap; gap: 0.5rem; justify-content: center; }

/* override Streamlit button inside chip container */
[data-testid="stHorizontalBlock"] [data-testid="column"] button {
    background: #1e1810 !important;
    border: 1px solid #332b1f !important;
    color: #a89070 !important;
    font-family: 'Jost', sans-serif !important;
    font-size: 0.75rem !important;
    font-weight: 400 !important;
    padding: 0.4rem 1.1rem !important;
    border-radius: 999px !important;
    white-space: nowrap !important;
    width: auto !important;
    letter-spacing: 0.3px !important;
    transition: all 0.2s !important;
    box-shadow: none !important;
}
[data-testid="stHorizontalBlock"] [data-testid="column"] button:hover {
    border-color: #c9a96e !important;
    color: #c9a96e !important;
    background: rgba(201,169,110,0.07) !important;
}

/* ── CHAT BUBBLES ── */
.bot-row { display: flex; align-items: flex-start; gap: 0.7rem; margin: 0.9rem 0; }
.bot-icon { color: #c9a96e; font-size: 0.9rem; margin-top: 0.25rem; flex-shrink: 0; }
.bot-bubble {
    background: #1c1710;
    border: 1px solid #2a2318;
    color: #ccc3b4;
    padding: 0.9rem 1.2rem;
    border-radius: 2px 14px 14px 14px;
    font-size: 0.87rem;
    line-height: 1.8;
    max-width: 88%;
}
.score-tag {
    font-size: 0.63rem;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: #4a4030;
    margin-top: 0.5rem;
}

.user-row { display: flex; justify-content: flex-end; margin: 0.9rem 0; }
.user-bubble {
    background: #211c13;
    border: 1px solid #3a3020;
    color: #e2d9cc;
    padding: 0.9rem 1.2rem;
    border-radius: 14px 2px 14px 14px;
    font-size: 0.87rem;
    line-height: 1.75;
    max-width: 78%;
}

/* ── INPUT ── */
.stTextInput > div > div > input {
    background: #1c1710 !important;
    border: 1px solid #2a2318 !important;
    border-radius: 6px !important;
    color: #e2d9cc !important;
    font-family: 'Jost', sans-serif !important;
    font-size: 0.87rem !important;
}
.stTextInput > div > div > input:focus {
    border-color: #c9a96e !important;
    box-shadow: none !important;
}
.stTextInput > div > div > input::placeholder { color: #3a3020 !important; }

/* ── SEND BUTTON ── */
.send-btn button {
    background: #c9a96e !important;
    color: #16120e !important;
    border: none !important;
    border-radius: 6px !important;
    font-weight: 500 !important;
    font-size: 0.82rem !important;
    letter-spacing: 1px !important;
    width: 100% !important;
    padding: 0.57rem !important;
}
.send-btn button:hover { background: #d9b97e !important; }

/* Fix send button alignment */
div[data-testid="stForm"] {
    border: none !important;
    padding: 0 !important;
    background: transparent !important;
}
div[data-testid="stForm"] [data-testid="column"]:last-child [data-testid="stFormSubmitButton"] button {
    background: #c9a96e !important;
    color: #16120e !important;
    border: none !important;
    border-radius: 6px !important;
    font-weight: 500 !important;
    font-size: 0.82rem !important;
    width: 100% !important;
    margin-top: 1.9rem !important;
}
div[data-testid="stForm"] [data-testid="column"]:last-child [data-testid="stFormSubmitButton"] button:hover {
    background: #d9b97e !important;
}
            
div[data-testid="stForm"] div[data-testid="column"]:last-child > div {
    width: 100%;
    margin-top: 0 !important;
}

/* ── CLEAR BUTTON ── */
.clear-btn button {
    background: transparent !important;
    border: 1px solid #2a2318 !important;
    color: #3a3020 !important;
    border-radius: 6px !important;
    font-size: 0.72rem !important;
    letter-spacing: 1px !important;
    width: 100% !important;
    padding: 0.4rem !important;
}
.clear-btn button:hover { color: #6a6050 !important; border-color: #3a3020 !important; }

/* ── FOOTER ── */
.footer {
    text-align: center;
    font-size: 0.65rem;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #2e2820;
    padding: 1.5rem 0;
}
            
</style>
""", unsafe_allow_html=True)

# ── FAQ DATA ─────────────────────────────────
FAQ_DATA = [
    {"question": "How do I apply for admission?",
     "answer": "Apply through the university's Admissions portal on the official website. Fill out the online form, upload required documents (transcripts, ID, references), and pay the application fee. Applications are reviewed within 2–4 weeks."},
    {"question": "What are the admission requirements?",
     "answer": "Requirements include: secondary education with minimum GPA 2.5, English proficiency (IELTS 6.0 or TOEFL 80+), two reference letters, a personal statement, and certified transcripts."},
    {"question": "When is the application deadline?",
     "answer": "Fall semester — June 30 · Spring semester — November 30 · Summer intake — March 31. Apply at least 6 weeks before your deadline."},
    {"question": "Is there an application fee?",
     "answer": "Yes — $50 for domestic and $75 for international students. Non-refundable. Payable online or at the Finance Office."},
    {"question": "How do I register for courses?",
     "answer": "Log in to the Student Portal → Course Registration → select your courses → confirm schedule. Registration opens 2 weeks before semester start."},
    {"question": "What is the deadline for course registration?",
     "answer": "Registration closes end of Week 1. Late registration (Week 2) incurs a $25 fee. After Week 2, written approval from your advisor is required."},
    {"question": "How many courses can I take per semester?",
     "answer": "Full-time: max 6 courses (18 credit hours). Part-time: max 3 courses (9 credit hours). Exceeding limits requires advisor approval."},
    {"question": "How do I drop or add a course?",
     "answer": "Add/drop is open via Student Portal in the first two weeks. After Week 2, submit a Course Change Request with your advisor's signature. Dropping after Week 4 results in a 'W' on your transcript."},
    {"question": "How much is the tuition fee?",
     "answer": "Undergraduate: $3,500/semester (full-time) · $650/credit hour (part-time). Postgraduate: $4,200/semester. International rates may differ — check with the Finance Office."},
    {"question": "When is the tuition payment deadline?",
     "answer": "Tuition is due by end of Week 2 each semester. Unpaid accounts are deregistered from courses. Payment plans available through the Finance Office."},
    {"question": "Are there scholarships available?",
     "answer": "Yes — merit scholarships (GPA 3.5+) covering 25–100% of tuition, and need-based grants. Apply via the Financial Aid Office before semester start."},
    {"question": "How do I pay my tuition fees?",
     "answer": "Online via Student Portal (card or bank transfer), or in person at the Finance Office. Always collect a receipt."},
    {"question": "What is the grading system?",
     "answer": "4.0 GPA scale — A: 90–100% (4.0) · B: 80–89% (3.0) · C: 70–79% (2.0) · D: 60–69% (1.0) · F: below 60% (0.0). Minimum 2.0 GPA for good standing."},
    {"question": "How do I check my grades?",
     "answer": "Grades are posted on the Student Portal under Academic Records within 2 weeks of semester end. Grade disputes must be raised within 10 business days."},
    {"question": "What is the attendance policy?",
     "answer": "Minimum 75% attendance required per course. Falling below may result in automatic failure. Medical or emergency absences must be reported with documentation."},
    {"question": "How do I apply for a leave of absence?",
     "answer": "Submit a Leave of Absence form via Student Portal or Academic Affairs Office with documentation and advisor approval. Leave can be up to 2 consecutive semesters."},
    {"question": "How do I appeal a grade?",
     "answer": "Submit a Grade Appeal Form to Academic Affairs within 10 business days of grade release. Include your student ID, course details, and explanation. Reviewed within 3 weeks."},
    {"question": "When are the exams scheduled?",
     "answer": "Timetables published on Student Portal 4 weeks before exam period. Finals: Weeks 15–16. Midterms: Weeks 7–8."},
    {"question": "What do I need to bring to exams?",
     "answer": "Bring your student ID and valid photo ID. Permitted materials vary by course — check your syllabus. No electronic devices unless explicitly allowed."},
    {"question": "What happens if I miss an exam?",
     "answer": "Contact the Academic Office within 48 hours with documentation. A Missed Exam Application may allow a makeup. Unexcused absences receive a zero."},
    {"question": "How do I access the library?",
     "answer": "Use your student ID card. Physical library: Mon–Fri 8am–10pm, Sat 9am–6pm. Digital library: 24/7 via Student Portal → Library Resources."},
    {"question": "How many books can I borrow?",
     "answer": "Undergrad: 5 books for 2 weeks. Postgrad: 8 books for 4 weeks. Renewable twice online. Late fee: $0.50/day/book."},
    {"question": "How do I get my student ID card?",
     "answer": "Visit Student Affairs with your admission letter, passport-sized photo, and proof of enrollment. Replacement cards cost $10 and take 3–5 business days."},
    {"question": "Is there a counselling service?",
     "answer": "Yes — free and confidential. Book online via Student Portal or walk in to the Student Wellness Center. Covers academic, mental health, career, and personal matters."},
    {"question": "What career support is available?",
     "answer": "The Career Development Center offers CV reviews, mock interviews, job placement, career fairs, and workshops on LinkedIn and networking."},
    {"question": "Is there student accommodation available?",
     "answer": "On-campus accommodation available first-come, first-served — from shared dorms to single en-suite rooms. Apply via Student Affairs before semester start."},
    {"question": "I forgot my student portal password",
     "answer": "Go to Student Portal → Forgot Password → enter your university email → follow reset link. Still locked out? Contact IT Help Desk at helpdesk@university.edu."},
    {"question": "How do I access university Wi-Fi?",
     "answer": "Connect to 'UniSecure'. Username: your student ID. Password: your portal password. Register your device at the IT Office on first use."},
    {"question": "How do I apply for graduation?",
     "answer": "Submit a Graduation Application via Student Portal in Month 3 of your final semester. Ensure all requirements are met and no outstanding fees remain."},
    {"question": "When is the graduation ceremony?",
     "answer": "June (Spring graduates) and December (Fall graduates). Invitations sent via university email 6 weeks before the event."},
    {"question": "How do I get my official transcripts?",
     "answer": "Request via Student Portal → Academic Records. Standard: 5–7 business days. Express (2 days): +$15. Available electronically or by post."},
]

# ── NLP ──────────────────────────────────────
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = text.lower().translate(str.maketrans('', '', string.punctuation))
    tokens = nltk.word_tokenize(text)
    return ' '.join(lemmatizer.lemmatize(w) for w in tokens if w not in stop_words)

processed_qs = [preprocess(d["question"]) for d in FAQ_DATA]
faq_answers  = [d["answer"] for d in FAQ_DATA]

def get_answer(query, threshold=0.15):
    p    = preprocess(query)
    mat  = TfidfVectorizer().fit_transform(processed_qs + [p])
    sims = cosine_similarity(mat[-1], mat[:-1])[0]
    idx  = sims.argmax()
    score = sims[idx]
    if score >= threshold:
        return faq_answers[idx], round(float(score) * 100, 1)
    return None, 0

# ── SESSION STATE ─────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = [{
        "role": "bot", "score": None,
        "text": "Hello — I'm UniBot, your university FAQ assistant. Ask me anything about admissions, fees, exams, registration, or student services."
    }]
if "pending" not in st.session_state:
    st.session_state.pending = None

# ── PROCESS CHIP CLICK ────────────────────────
if st.session_state.pending:
    q = st.session_state.pending
    st.session_state.pending = None
    st.session_state.messages.append({"role": "user", "text": q, "score": None})
    ans, score = get_answer(q)
    st.session_state.messages.append({
        "role": "bot",
        "text": ans if ans else "I don't have an answer for that yet. Try rephrasing, or contact info@university.edu.",
        "score": score if ans else None
    })

# ── HEADER ───────────────────────────────────
st.markdown("""
<div class="hdr">
  <p class="hdr-title">UNI<span class="hdr-accent">.</span>BOT</p>
  <p class="hdr-sub">Student FAQ Assistant</p>
</div>
<hr class="divider">
""", unsafe_allow_html=True)

# ── CHIPS — using columns with auto width trick ──
suggestions = [
    "How do I register?",
    "Grants & Aid",
    "Attendance policy",
    "Exam schedule",
    "Reset password",
    "Tuition deadline",
]

st.markdown('<p class="chips-label">Quick questions</p>', unsafe_allow_html=True)

# Use columns equal to number of chips
cols = st.columns(len(suggestions))
for i, s in enumerate(suggestions):
    with cols[i]:
        if st.button(s, key=f"chip_{i}"):
            st.session_state.pending = s
            st.rerun()

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ── CHAT ─────────────────────────────────────
for msg in st.session_state.messages:
    if msg["role"] == "bot":
        score_html = f'<div class="score-tag">confidence · {msg["score"]}%</div>' if msg.get("score") else ""
        st.markdown(f"""
        <div class="bot-row">
          <div class="bot-icon">✦</div>
          <div class="bot-bubble">{msg['text']}{score_html}</div>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="user-row">
          <div class="user-bubble">{msg['text']}</div>
        </div>""", unsafe_allow_html=True)

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ── INPUT ─────────────────────────────────────
with st.form(key="chat_form", clear_on_submit=True):
    c1, c2 = st.columns([5, 1])
    with c1:
        user_input = st.text_input("q", placeholder="Type your question here...",
                                   label_visibility="collapsed", key="user_input")
    with c2:
        send = st.form_submit_button("Send →", use_container_width=True)

if send and user_input.strip():
    st.session_state.messages.append({"role": "user", "text": user_input, "score": None})
    with st.spinner(""):
        time.sleep(0.3)
        ans, score = get_answer(user_input)
    st.session_state.messages.append({
        "role": "bot",
        "text": ans if ans else "I don't have an answer for that yet. Try rephrasing, or contact info@university.edu.",
        "score": score if ans else None
    })
    st.rerun()

# ── CLEAR ────────────────────────────────────
if len(st.session_state.messages) > 1:
    st.markdown('<div class="clear-btn">', unsafe_allow_html=True)
    if st.button("clear conversation"):
        st.session_state.messages = [{
            "role": "bot", "score": None,
            "text": "Hello — I'm UniBot, your university FAQ assistant. Ask me anything about admissions, fees, exams, registration, or student services."
        }]
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="footer">CodeAlpha AI Internship · Task 2 · FAQ Chatbot</div>', unsafe_allow_html=True)
