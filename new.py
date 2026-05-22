import streamlit as st    # For building the web app
import os                 # For system-level settings
import re                  # For text cleaning (not heavily used)
import math             
import spacy          # For NLP tasks like similarity & tokenization
import nltk             # For NLTK text features
import PyPDF2           # For reading PDF files
import pandas as pd      
from collections import Counter   # For counting word frequencies
from nltk.corpus import stopwords  # For removing common words like "the", "is"
from nltk.stem import PorterStemmer
from nltk.tag import pos_tag
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

# Download NLTK resources if not already present
nltk.download("punkt")
nltk.download("words")
nltk.download("maxent_ne_chunker")
nltk.download("averaged_perceptron_tagger")
nltk.download("stopwords")

ps = PorterStemmer()
threadpool_limits(limits=1, user_api="openmp")
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

nlp = spacy.load("en_core_web_sm")
stop = set(stopwords.words("english"))
corpus = []

# ---------------- PDF Extractor ----------------
def extract_text_from_pdf(pdf_file):
    text = ""
    reader = PyPDF2.PdfReader(pdf_file)
    num_pages = len(reader.pages)
    if num_pages >= 100:
        num_pages = 100
    for page_num in range(num_pages):
        page = reader.pages[page_num]
        text += page.extract_text()
    return text

# ---------------- Sentence Split ----------------
def split_into_sentences(text):
    text = " " + text + "  "
    text = text.replace("\n", " ")
    text = text.replace(".",".<stop>")
    text = text.replace("?","?<stop>")
    text = text.replace("!","!<stop>")
    sentences = text.split("<stop>")
    sentences = sentences[:-1]
    return [s.strip() for s in sentences]

# ---------------- Numeric Feature Extraction ----------------
def numeric_data(sent_tokens):
    global corpus
    h = {}

    # Feature 1: sentence length
    for i in sent_tokens:
        h[i] = len(i.split(" "))

    # Feature 2: word frequency
    freq = Counter(" ".join(sent_tokens).split())
    for i in sent_tokens:
        score = 0
        for word in i.split():
            score += freq[word]
        h[i] += score

    # Feature 3: TF-IDF score
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(sent_tokens)
    scores = X.sum(axis=1).A1
    for idx, sentence in enumerate(sent_tokens):
        h[sentence] += scores[idx]

    return h


def answer_question(text, question):
    try:
        if len(question.strip()) < 3:
            return "Please ask a proper question."

        doc = nlp(text)
        sentences = list(doc.sents)

        q_doc = nlp(question)

        best_sentence = None
        best_score = 0

        for sentence in sentences:
            s_doc = nlp(sentence.text)
            score = q_doc.similarity(s_doc)

            if score > best_score:
                best_score = score
                best_sentence = sentence.text
        
        # ---- Stronger validation ----
        # 1. Higher similarity threshold
        if best_score < 0.45:
            return "No relevant answer found."

        # 2. Check keyword matching
        q_keywords = set([w.text.lower() for w in q_doc if w.is_alpha and not w.is_stop])
        s_keywords = set(best_sentence.lower().split())

        if len(q_keywords.intersection(s_keywords)) == 0:
            return "No relevant answer found."

        # 3. Avoid very short generic answers
        if len(best_sentence.split()) < 5:
            return "No relevant answer found."

        return best_sentence

    except Exception as e:
        return f"Error processing question: {e}"



# ---------------- Summarizer ----------------
def get_data(text, question, answer, word_limit=200):
    global corpus
    corpus = []

    sent_tokens = split_into_sentences(text)
    sent_tokens = [s for s in sent_tokens if s.strip() != ""]
    sent_tokens = list(dict.fromkeys(sent_tokens))  # remove duplicates

    h = numeric_data(sent_tokens)

    # Sort by score
    sorted_sents = sorted(h.items(), key=lambda x: x[1], reverse=True)

    summary = ""
    total_words = 0
    for sentence, score in sorted_sents:
        words_in_sentence = len(sentence.split())
        if total_words + words_in_sentence <= word_limit:
            summary += " " + sentence
            total_words += words_in_sentence
        else:
            break
    return summary.strip()

# ---------------- Streamlit App ----------------
def main():
    st.title("📄 PDF Summarizer & QnA with NLP")

    uploaded_pdf = st.file_uploader("Upload your PDF file", type=["pdf"])
    word_limit = st.number_input("Word limit for summary", min_value=20, max_value=500, value=100)

    if uploaded_pdf:
        with st.spinner("Extracting text..."):
            text = extract_text_from_pdf(uploaded_pdf)

        if st.button("Generate Summary"):
            summary = get_data(text, "", 0, word_limit)
            st.subheader("📌 Summary")
            st.write(summary)

        st.subheader("Ask a Question")
        question = st.text_input("Enter your question based on the PDF")

        if st.button("Get Answer"):
            summary = get_data(text, "", 0, 200)   # create short summary first
            answer = answer_question(summary, question)
            st.success(answer)


if __name__ == "__main__":
    main()
