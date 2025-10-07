# from re import search
#
# import streamlit as st
# import pickle
# import PyPDF2
# import docx
# from io import BytesIO
# import re
# import nltk
# import string
#
# from nltk import extract
# from nltk.corpus import stopwords
# from nltk.stem import WordNetLemmatizer,PorterStemmer
# from nltk.tokenize import word_tokenize
# from contractions import fix
#
# # load the train model
# model=pickle.load(open("model.pkl",'rb'))
# tfidf=pickle.load(open('vectorizer.pkl','rb'))
#
# nltk.download("punkt")
# nltk.download("stopwords")
# nltk.download("wordnet")
# nltk.download("punkt_tab")
#
# stop_words = set(stopwords.words('english'))
# lemitizer = WordNetLemmatizer()
#
#
# def clean_text_advance(text):
#     text = fix(text)  # for contraction
#     # lowecasing
#     text = text.lower()
#     # remove urls
#     text = re.sub(r'http\S+|www\.\S+', '', text)
#     # remove html tags
#     text = re.sub(r'<.*?>', '', text)
#     # remove pnctuation
#     text = text.translate(str.maketrans('', '', string.punctuation))
#     # tokenization
#     tokens = word_tokenize(text)
#     # remove stopwords or lemitization
#     clean_tokens = [lemitizer.lemmatize(word) for word in tokens if
#                     word not in stop_words]  # this is in list so convert
#
#     # join by strring
#     cleaned_text= ' '.join(clean_tokens)
#     # remove excessive whutespaces
#     cleaned_text=re.sub(r'\s+', ' ', cleaned_text).strip()
#     return cleaned_text
#
# # functio to predict sarcasm
# def detect_sarcasm(new_headline):
#     cleaned_headline = clean_text_advance(new_headline)
#     features = tfidf.transform([cleaned_headline])
#     pred = model.predict(features)
#     if pred[0] == 1:
#         return (" sarcastic")
#     else:
#         return("not sarcastic")
#
# # def extract_text_from_pdf(upload_file):
# #     pdf_reader = PyPDF2.PdfFileReader(open(upload_file, "rb"))
# #
# #     text=""
# #     for page in pdf_reader.pages:
# #         text += page.extractText()+"\n"
# #     return text.strip()
#
# from PyPDF2 import PdfReader
#
# def extract_text_from_pdf(upload_file):
#     pdf_reader = PdfReader(upload_file)
#     text = ""
#     for page in pdf_reader.pages:
#         text += page.extract_text() + "\n"
#     return text.strip()
#
# def extract_text_from_text(upload_file):
#     return upload_file.read().decode("utf-8").strip()
#
#
# def extract_text_from_docx(upload_file):
#     doc = docx.Document(upload_file)
#     text = ""
#     for paragraph in doc.paragraphs:
#         text += paragraph.text + "\n"
#     return text.strip()
#
#
# # stramlit app ===============
# st.sidebar.header("Sarcasm Details")
# st.sidebar.info("You can check if a text is sarcastic or not.\n\n"
#     " Upload a PDF or DOC file, or\n"
#     " Type your own text in the box.\n\n"
#     "The system will analyze the text and tell you whether it is sarcastic."
#     "this app provides an easy to read preiction of whether the text is sarcastic or not")
#
# # streamlit app interface
# st.title("Sarcasm Detection")
# st.markdown("""This app detects sarcasm using advanced machine learning model """)
#
# # footer at the bottom of the sidebar
# st.sidebar.markdown('-----')
#
#
# # file uploader
# uploaded_file = st.file_uploader("Upload PDF,txt or DOCX File",type=["pdf","txt","docx"])
#
# # search input
# search_query = st.text_input("or directly check input to check sarcasm ")
#
# # button
# if st.button("Detect Sarcasm "):
#     if uploaded_file is not None:
#         if uploaded_file.type==("application/pdf"):
#             headline=extract_text_from_pdf(uploaded_file)
#         elif uploaded_file.type==("text/plain"):
#             headline=extract_text_from_text(uploaded_file)
#         elif uploaded_file.type==("application/vnd.openxmlformats.wordprocessingml.document"):
#             headline=extract_text_from_docx(uploaded_file)
#         else:
#             headline=""
#
#         if headline:
#             st.write("Extracted text:", headline)
#             result=detect_sarcasm(headline)
#             st.success(result)
#         else:
#             st.warning("No text could be extract from this please try another file ")
#
#     elif search_query:
#         result=detect_sarcasm(search_query)
#         st.success(result)
#     else:
#         st.error("please upload a file oe enter some text ")
import streamlit as st
import pickle
import PyPDF2
import docx  # For reading .docx files
from io import BytesIO
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from contractions import fix  # To handle contractions like don't -> do not

# Load the trained model and TF-IDF vectorizer
model = pickle.load(open("model.pkl", "rb"))
tfidf = pickle.load(open("vectorizer.pkl", "rb"))

nltk.download('punkt')
nltk.download('punkt_tab')  # This might be necessary if punkt_tab is specifically required
nltk.download('stopwords')
nltk.download('wordnet')

# Initialize stopwords and lemmatizer
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text_advanced(text):
    # Expand contractions
    text = fix(text)

    # Remove URLs
    text = re.sub(r'http\S+', '', text)

    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)

    # Convert to lowercase
    text = text.lower()

    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Tokenize the text
    tokens = word_tokenize(text)

    # Remove stopwords and lemmatize
    cleaned_tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]

    # Join tokens back to a single string
    cleaned_text = ' '.join(cleaned_tokens)

    # Remove excessive whitespaces
    cleaned_text = re.sub(r'\s+', ' ', cleaned_text).strip()

    return cleaned_text

# Function to predict sarcasm
def detect_sarcasm(new_headline):
    cleaned_headline = clean_text_advanced(new_headline)
    transformed_headline = tfidf.transform([cleaned_headline])
    prediction = model.predict(transformed_headline)

    if prediction == 1:
        return "Sarcastic"
    else:
        return "Not Sarcastic"

# Function to extract text from a PDF
def extract_text_from_pdf(uploaded_file):
    pdf_reader = PyPDF2.PdfReader(BytesIO(uploaded_file.read()))
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text() + "\n"
    return text.strip()

# Function to extract text from a DOCX file
def extract_text_from_docx(uploaded_file):
    doc = docx.Document(uploaded_file)
    text = "\n".join([para.text for para in doc.paragraphs])
    return text.strip()

# Function to extract text from a TXT file
def extract_text_from_txt(uploaded_file):
    return uploaded_file.read().decode("utf-8").strip()

# Description for the app
st.sidebar.header("About the Sarcasm Detection App ")
st.sidebar.info("""
**Sarcasm Detection App** allows you to detect sarcasm in text through three methods:
1. Upload a PDF, TXT, or DOCX document, and the app will extract the text and analyze it to check for sarcasm.
2. Enter text directly into the search bar, and the app will detect whether it contains sarcasm.

**Output:** The app provides an easy-to-read prediction of whether the text is 'Sarcastic' or 'Not Sarcastic'. 
Whether you're analyzing customer reviews, social media comments, or any other text, this app simplifies sarcasm detection.
""")

# Streamlit app interface
st.title("Sarcasm Detection App")
st.markdown("This app detects **sarcasm** in text using advanced **machine learning models**. "
            "You can upload **PDF, TXT, DOCX** files or input text directly. Let's see if the text has a sarcastic tone!")
# Footer at the bottom of the sidebar
st.sidebar.markdown("---")



# File uploader for PDF, TXT, and DOCX files
uploaded_file = st.file_uploader("Upload a PDF, TXT, or DOCX file", type=["pdf", "txt", "docx"])

# Text input for the search query
search_query = st.text_input("Or, directly input the text to check for sarcasm:")

# Button to make the prediction
if st.button("Detect Sarcasm"):
    # If a PDF file is uploaded
    if uploaded_file is not None:
        # Determine file type and extract text accordingly
        if uploaded_file.type == "application/pdf":
            headline = extract_text_from_pdf(uploaded_file)
        elif uploaded_file.type == "text/plain":
            headline = extract_text_from_txt(uploaded_file)
        elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
            headline = extract_text_from_docx(uploaded_file)
        else:
            headline = ""

        if headline:
            result = detect_sarcasm(headline)
            st.success(f"Prediction (from uploaded file): **{result}**")
        else:
            st.warning("No text could be extracted from the uploaded file. Please try another file.")

    # If a search query is provided
    elif search_query:
        result = detect_sarcasm(search_query)
        st.success(f"Prediction (from input text): **{result}**")
    else:
        st.error("Please upload a file or enter some text to get a prediction.")

# Footer for added professionalism
st.markdown("This is a test message")
