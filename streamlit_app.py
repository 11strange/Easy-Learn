import streamlit as st
import os
import tempfile
import re # Import regex for parsing LLM output
from model import initialize_rag_model, handle_user_input # Import functions from model.py

# --- Streamlit Page Configuration ---
st.set_page_config(page_title="PDF AI Assistant", layout="wide")
st.title("📄 Easy-Learn: Q&A, Quiz, and Summarization")
st.markdown("Upload a PDF document, then choose how you want to interact with its content.")

# --- Session State Initialization ---
# This is crucial for maintaining quiz state across Streamlit reruns
if 'current_quiz' not in st.session_state:
    st.session_state.current_quiz = None
if 'user_answers' not in st.session_state:
    st.session_state.user_answers = {}
if 'quiz_submitted' not in st.session_state:
    st.session_state.quiz_submitted = False
if 'retriever_ready' not in st.session_state:
    st.session_state.retriever_ready = False # Track if model is ready

# --- OpenAI API Key Setup ---
if "OPENAI_API_KEY" in st.secrets:
    os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]
else:
    st.warning(
        "OpenAI API key not found. Please set it in Streamlit secrets for deployment "
        "or as an environment variable for local development. "
        "The application will not function without it."
    )

# --- Function to parse LLM's raw quiz output ---
def parse_quiz_output(quiz_text):
    questions_section_match = re.search(r'\*\*Questions:\*\*\s*\n\n(.*?)\n\n\*\*Answer Key:\*\*', quiz_text, re.DOTALL)
    answer_key_section_match = re.search(r'\*\*Answer Key:\*\*\s*\n\n(.*)', quiz_text, re.DOTALL)

    if not questions_section_match or not answer_key_section_match:
        st.error("Could not parse quiz output into questions and answer key. Please try again or check the format.")
        return None

    questions_text = questions_section_match.group(1).strip()
    answer_key_text = answer_key_section_match.group(1).strip()

    parsed_questions = []
    
    # Split questions by number (1., 2., etc.)
    # This regex is made more robust to handle potential leading newlines/spaces
    question_blocks = re.split(r'\n(?=\d+\.\s)', questions_text) 
    
    # Clean up and process each question block
    current_q_num = 1
    for block in question_blocks:
        block = block.strip()
        if not block:
            continue

        # Use a more flexible regex to capture question and options
        # It handles optional hyphen before A/B/C/D and ensures each option is captured.
        # It expects the options to be on separate lines because of the prompt engineering.
        q_match = re.match(r'^\d+\.\s*(.*?)\?\s*\n\s*-?\s*A\.\s*(.*?)\s*\n\s*-?\s*B\.\s*(.*?)\s*\n\s*-?\s*C\.\s*(.*?)\s*\n\s*-?\s*D\.\s*(.*)$', block, re.DOTALL)
        
        if q_match:
            question_text = q_match.group(1).strip()
            options = [
                f"A. {q_match.group(2).strip()}",
                f"B. {q_match.group(3).strip()}",
                f"C. {q_match.group(4).strip()}",
                f"D. {q_match.group(5).strip()}"
            ]
            parsed_questions.append({
                "question_text": question_text,
                "options": options,
                "q_num_display": current_q_num # Use sequential number for display
            })
            current_q_num += 1
        else:
            st.warning(f"Could not parse question block starting: '{block[:100]}...'")

    parsed_answer_key_with_explanation = {}
    for line in answer_key_text.split('\n'):
        line = line.strip()
        if not line:
            continue
        # Only match '1. A - Explanation' type answers
        answer_match = re.match(r'(\d+)\.\s*([A-D])\s*-\s*(.*)', line) 
        if answer_match:
            q_num = int(answer_match.group(1))
            correct_option_letter = answer_match.group(2)
            explanation = answer_match.group(3).strip()
            parsed_answer_key_with_explanation[q_num] = {
                "correct_option_letter": correct_option_letter,
                "explanation": explanation
            }
        else:
            st.warning(f"Could not parse answer key line: '{line}'")

    # Final validation and combination
    final_quiz_data = []
    for i, q_data in enumerate(parsed_questions):
        q_num = i + 1 # Use 1-based index for matching with answer key
        if q_num in parsed_answer_key_with_explanation:
            final_quiz_data.append({
                "question_text": q_data['question_text'],
                "options": q_data['options'],
                "correct_answer_letter": parsed_answer_key_with_explanation[q_num]["correct_option_letter"],
                "explanation": parsed_answer_key_with_explanation[q_num]["explanation"] 
            })
        else:
            st.warning(f"No complete answer (with explanation) found for question {q_num} in the answer key. This question will be skipped.")
    
    if not final_quiz_data:
        st.error("No complete questions with answers could be parsed from the quiz response.")
        return None

    return final_quiz_data

# --- Function to reset quiz state ---
def reset_quiz():
    st.session_state.current_quiz = None
    st.session_state.user_answers = {}
    st.session_state.quiz_submitted = False
    # st.rerun() # Uncomment if you want immediate UI clear on mode change

# --- Cache model initialization ---
@st.cache_resource(show_spinner=False)
def get_rag_model_components(file_content_bytes):
    if not file_content_bytes:
        return None, None

    if "OPENAI_API_KEY" not in os.environ:
        st.error("OpenAI API key is not set, cannot initialize RAG model.")
        return None, None

    vector_store, qa_chain = None, None
    tmp_file_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(file_content_bytes)
            tmp_file_path = tmp_file.name

        st.info("Initializing RAG model. This might take a moment...")
        vector_store, qa_chain = initialize_rag_model(tmp_file_path)
        
        if vector_store and qa_chain:
            st.success("Model initialized successfully!")
            st.session_state.retriever_ready = True
        else:
            st.error("Failed to initialize the RAG model. Check the PDF content or API key setup (see terminal for details).")
            st.session_state.retriever_ready = False
    except Exception as e:
        st.error(f"An error occurred during model initialization: {e}")
        st.session_state.retriever_ready = False
    finally:
        if tmp_file_path and os.path.exists(tmp_file_path):
            os.unlink(tmp_file_path)
    
    return vector_store, qa_chain

# --- Main App Logic ---

# --- Sidebar for PDF upload ---
st.sidebar.header("Upload your PDF Document")
uploaded_file = st.sidebar.file_uploader("Choose a PDF file", type="pdf") 

# Initialize model components (outside of conditional blocks)
vector_store = None
qa_chain = None

if uploaded_file is not None:
    file_content_bytes = uploaded_file.getvalue()
    
    with st.spinner("Preparing the RAG model... (This might take a moment depending on PDF size)"):
        vector_store, qa_chain = get_rag_model_components(file_content_bytes)

    if st.session_state.retriever_ready:
        st.subheader("Choose your interaction mode:")
        interaction_mode = st.radio(
            "What would you like to do?",
            ("Summarize", "Question and Answer", "Generate Quiz"),
            index=1, 
            key="interaction_mode",
            on_change=reset_quiz 
        )
        
        # --- Conditional UI based on interaction mode ---
        if interaction_mode == "Summarize":
            if st.session_state.current_quiz: 
                reset_quiz() 
            st.subheader("Summarization Options")
            summary_type = st.selectbox(
                "Select summary type:",
                ("Normal", "Code-focused", "Mathematical"),
                key="summary_type_select"
            )
            summary_length = st.selectbox(
                "Select summary length:",
                ("Small (1-2 sentences)", "Medium (1-2 paragraphs)", "Long (detailed)"),
                key="summary_length_select"
            )
            st.info(f"You've chosen to generate a {summary_length}, {summary_type} summary.")
            user_query = "Please generate a summary based on the document."
            if st.button("Get Summary"):
                with st.spinner("Generating summary..."):
                    response = handle_user_input(
                        user_query, vector_store, qa_chain,
                        interaction_mode=interaction_mode,
                        summary_type=summary_type,
                        summary_length=summary_length
                    )
                    st.write("### Your Summary:")
                    st.markdown(response)

        elif interaction_mode == "Question and Answer":
            if st.session_state.current_quiz: 
                reset_quiz()
            user_query = st.text_area(
                "Ask your question about the document:", 
                height=100,
                placeholder="e.g., 'What is a static cost model? Explain in 250 words.'",
                key="qa_input"
            )
            if st.button("Get Answer"):
                if user_query:
                    with st.spinner("Generating answer..."):
                        response = handle_user_input(
                            user_query, vector_store, qa_chain, 
                            interaction_mode=interaction_mode
                        )
                        st.write("### Your Answer:")
                        st.markdown(response)
                else:
                    st.warning("Please enter a query.")
        
        elif interaction_mode == "Generate Quiz":
            st.subheader("Quiz Options")
            num_quiz_questions = st.number_input(
                "Number of questions:", 
                min_value=3, max_value=10, value=5, step=1,
                key="num_quiz_questions"
            )
            quiz_difficulty = st.selectbox(
                "Difficulty Level:",
                ("Basic", "Medium", "Hard"),
                key="quiz_difficulty"
            )
            quiz_topic = st.text_input(
                "Optional: Enter a specific topic for the quiz (e.g., 'static cost model')",
                placeholder="Leave blank for general quiz on document content",
                key="quiz_topic"
            )
            
            if st.button("Generate Quiz", key="generate_quiz_button"):
                reset_quiz() 
                quiz_user_query = f"Generate a quiz with {num_quiz_questions} questions about {quiz_topic if quiz_topic else 'the document content'}."
                st.info(f"Generating a {quiz_difficulty} quiz with {num_quiz_questions} questions...")
                with st.spinner("Generating questions and answer key..."):
                    raw_quiz_response = handle_user_input(
                        quiz_user_query, vector_store, qa_chain, 
                        interaction_mode=interaction_mode,
                        num_quiz_questions=num_quiz_questions,
                        quiz_difficulty=quiz_difficulty
                    )
                    
                    if raw_quiz_response.lower().strip() == "i don't know.":
                        st.error("I couldn't generate a quiz based on the provided context. Please try a different topic or document.")
                    else:
                        parsed_quiz = parse_quiz_output(raw_quiz_response)
                        if parsed_quiz and len(parsed_quiz) > 0: 
                            st.session_state.current_quiz = parsed_quiz
                            st.session_state.user_answers = {i: None for i in range(len(parsed_quiz))}
                            st.session_state.quiz_submitted = False
                            st.success(f"Quiz generated with {len(parsed_quiz)} questions! Answer the questions below.")
                            st.rerun() 
                        else:
                            st.error("Failed to parse the generated quiz or no questions were found. The format might be unexpected. Please try again.")
            
            if st.session_state.current_quiz and not st.session_state.quiz_submitted:
                st.markdown("---")
                st.subheader("Your Quiz:")
                with st.form("quiz_form"):
                    for i, q_data in enumerate(st.session_state.current_quiz):
                        st.markdown(f"**Question {i+1}:** {q_data['question_text']}")
                        selected_option = st.radio(
                            "Choose an option:",
                            q_data['options'],
                            key=f"q{i}_radio",
                            index=None 
                        )
                        st.session_state.user_answers[i] = selected_option
                        st.markdown("---") 

                    submit_quiz_button = st.form_submit_button("Submit Quiz")
                    if submit_quiz_button:
                        st.session_state.quiz_submitted = True
                        st.rerun() 

            if st.session_state.quiz_submitted:
                st.markdown("---")
                st.subheader("Quiz Results:")
                score = 0
                total_questions = len(st.session_state.current_quiz)

                for i, q_data in enumerate(st.session_state.current_quiz):
                    user_ans_text = st.session_state.user_answers.get(i)
                    correct_ans_letter = q_data['correct_answer_letter']
                    correct_explanation = q_data['explanation'] 

                    user_ans_letter = None
                    if user_ans_text:
                        match_letter = re.match(r'([A-D])\.', user_ans_text)
                        if match_letter:
                            user_ans_letter = match_letter.group(1)

                    is_correct = (user_ans_letter == correct_ans_letter)
                    
                    if is_correct:
                        score += 1
                        st.success(f"**Question {i+1}: Correct!**")
                    else:
                        st.error(f"**Question {i+1}: Incorrect.**")
                    
                    st.markdown(f"**Your Answer:** {user_ans_text if user_ans_text else 'No answer selected'}")
                    st.markdown(f"**Correct Answer:** {correct_ans_letter}. {next((opt for opt in q_data['options'] if opt.startswith(f'{correct_ans_letter}.')), 'N/A')}")
                    st.info(f"**Explanation:** {correct_explanation}") 
                    
                    st.markdown(f"**Question:** {q_data['question_text']}")
                    for option in q_data['options']:
                        st.markdown(f"  {option}")
                    st.markdown("---")

                st.write(f"### You scored {score} out of {total_questions}!")
                
                col1, col2 = st.columns(2)
                with col1:
                    if st.button("Generate New Quiz", key="new_quiz_button"):
                        reset_quiz()
                        st.rerun()
                with col2:
                    if st.button("Retake This Quiz", key="retake_quiz_button"):
                        st.session_state.user_answers = {i: None for i in range(len(st.session_state.current_quiz))}
                        st.session_state.quiz_submitted = False
                        st.rerun()
    else:
        st.error("The RAG model could not be initialized or is not ready. Please check the uploaded PDF and your OpenAI API key.")
        if uploaded_file is None:
             st.info("Please upload a PDF file from the sidebar to begin interacting with your document using AI.")
else:
    st.info("Please upload a PDF file from the sidebar to begin interacting with your document using AI.")


st.markdown("---")
st.markdown("")