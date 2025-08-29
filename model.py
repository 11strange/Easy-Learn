import os
import logging
import traceback
import re 

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import PyPDFLoader
from langchain.vectorstores import Chroma
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.chat_models import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

# Configure Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Global Constants for Configuration ---
DEFAULT_CHUNK_SIZE = 1500
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_RETRIEVER_K = 20 # General K for Q&A
SUMMARY_RETRIEVER_K = 15   
QUIZ_RETRIEVER_K = 10 
# New: Specialized K for mathematical/code queries
SPECIALIZED_QA_RETRIEVER_K = 25 # Even higher K for very specific, detailed requests

def initialize_rag_model(pdf_file_path: str):
    """
    Initializes RAG model components: loads PDF, splits into chunks, creates embeddings,
    vector store, and LLMChain.
    """
    try:
        if "OPENAI_API_KEY" not in os.environ:
            logger.error("OPENAI_API_KEY environment variable not set. Please set it securely.")
            raise ValueError("OPENAI_API_KEY environment variable not set.")
        
        logger.info(f"Attempting to load PDF from: {pdf_file_path}")
        loader = PyPDFLoader(pdf_file_path)
        docs = loader.load()
        
        if not docs:
            logger.warning("PDF loaded successfully, but it contains no pages/content or content could not be extracted.")
            return None, None
        logger.info(f"Loaded {len(docs)} pages from PDF.")

        full_text = " ".join(doc.page_content for doc in docs)
        splitter = RecursiveCharacterTextSplitter(chunk_size=DEFAULT_CHUNK_SIZE, chunk_overlap=DEFAULT_CHUNK_OVERLAP)
        chunks = splitter.create_documents([full_text])
        
        if not chunks:
            logger.warning("No text chunks were created from the PDF content. Is the PDF empty or unreadable?")
            return None, None
        logger.info(f"Created {len(chunks)} chunks from PDF with chunk_size={DEFAULT_CHUNK_SIZE}, overlap={DEFAULT_CHUNK_OVERLAP}.")

        embedding = OpenAIEmbeddings()
        logger.info("OpenAIEmbeddings initialized.")
        vector_store = Chroma.from_documents(chunks, embedding=embedding)
        logger.info("Chroma vector store created from documents.")

        llm = ChatOpenAI(temperature=0, model_name="gpt-3.5-turbo") 
        logger.info(f"ChatOpenAI LLM initialized with model: {llm.model_name}.")

        combined_prompt = PromptTemplate(
            template="""
You are an AI assistant helping a user interact with a PDF document. Your task is to respond based **ONLY** on the provided context.

Context:
{context}

User Request:
{user_input}

Your Response:
""",
            input_variables=["context", "user_input"]
        )

        qa_chain = LLMChain(llm=llm, prompt=combined_prompt)
        logger.info("LLMChain for various tasks created.")
        
        return vector_store, qa_chain

    except Exception as e:
        logger.error(f"Error initializing RAG model: {e}")
        traceback.print_exc()
        return None, None


def handle_user_input(
    user_query: str, 
    vector_store: Chroma, 
    qa_chain: LLMChain,
    interaction_mode: str, 
    summary_type: str = "", 
    summary_length: str = "",
    num_quiz_questions: int = 0, 
    quiz_difficulty: str = ""
):
    """
    Handles user input by retrieving context and passing it to LLMChain,
    dynamically adjusting behavior based on interaction mode and summary options.
    """
    if not vector_store or not qa_chain:
        logger.error("Model components not initialized when handle_user_input was called.")
        return "Model components not initialized. Please ensure PDF is loaded and API key is set."

    llm_user_input = user_query 
    current_k = DEFAULT_RETRIEVER_K 
    current_search_type = "mmr" # Default search type

    if interaction_mode == "Summarize":
        current_k = SUMMARY_RETRIEVER_K 
        
        length_instruction = ""
        if summary_length == "Small (1-2 sentences)":
            length_instruction = "Provide a very concise summary, ideally 1-2 sentences long."
        elif summary_length == "Medium (1-2 paragraphs)":
            length_instruction = "Provide a summary that is 1 to 2 paragraphs long, covering the main points."
        elif summary_length == "Long (detailed)":
            length_instruction = "Provide a detailed and comprehensive summary, typically 3 or more paragraphs, capturing all major aspects."
        
        type_instruction = ""
        if summary_type == "Code-focused":
            type_instruction = (
                "Actively identify and deeply incorporate technical aspects, code snippets, or algorithms into the summary. "
                "If such content is present in the context, your summary MUST be primarily focused on these elements, providing technical detail. "
                "If, after thorough examination, no relevant code/technical content is found, then provide a normal, general summary instead."
            )
        elif summary_type == "Mathematical":
            type_instruction = (
                "Actively identify and deeply incorporate mathematical concepts, formulas, or derivations into the summary. "
                "If such content is present in the context, your summary MUST be primarily focused on these elements, explaining the mathematical ideas. "
                "If, after thorough examination, no relevant mathematical content is found, then provide a normal, general summary instead."
            )
        else: # Normal summary
            type_instruction = "Provide a general summary."

        llm_user_input = (
            f"Please generate a summary of the provided context. "
            f"{length_instruction} {type_instruction} "
            f"If the context is entirely insufficient for any summary, state 'I don't know'."
        )
        logger.info(f"Constructed summary prompt: {llm_user_input}")

    elif interaction_mode == "Generate Quiz":
        current_k = QUIZ_RETRIEVER_K 
        
        quiz_topic = ""
        topic_match = re.search(r'about\s+(.*)', user_query, re.IGNORECASE)
        if topic_match and topic_match.group(1).strip() != "the document content":
            quiz_topic = f" on the topic of '{topic_match.group(1).strip()}'"
        else:
            quiz_topic = " from the document's content"

        llm_user_input = (
            f"Generate **exactly {num_quiz_questions} multiple-choice questions** (MCQs){quiz_topic}. "
            f"Each question should be of **{quiz_difficulty.lower()} difficulty**. "
            "Follow this exact Markdown format carefully for clear readability and easy parsing, with each option on its own line:\n\n"
            "**Questions:**\n\n"
            "1. [Question text here]?\n" 
            "   A. [Option A text]\n"
            "   B. [Option B text]\n"
            "   C. [Option C text]\n"
            "   D. [Option D text]\n\n"
            "2. [Question text here]?\n"
            "   A. [Option A text]\n"
            "   B. [Option B text]\n"
            "   C. [Option C text]\n"
            "   D. [Option D text]\n\n"
            "(... continue this numbered question and options format for all {num_quiz_questions} questions ...)\n\n"
            "**Answer Key:**\n\n"
            "1. [Correct Option Letter] - [Brief explanation why this is correct]\n" 
            "2. [Correct Option Letter] - [Brief explanation why this is correct]\n" 
            "(... continue this numbered answer key format for all {num_quiz_questions} answers ...)\n\n"
            "Ensure the questions are clear and the four options are distinct and plausible. "
            "The correct option should be among A, B, C, D. "
            "If the context is insufficient to create questions, state 'I don't know'."
        )
        logger.info(f"Constructed quiz prompt: {llm_user_input}")

    elif interaction_mode == "Question and Answer":
        current_k = DEFAULT_RETRIEVER_K # Use default K initially
        
        word_count_instruction = ""
        match = re.search(r'in\s+(\d+)\s+words', user_query, re.IGNORECASE)
        if match:
            num_words = match.group(1)
            word_count_instruction = (
                f"Your response MUST be a detailed explanation of approximately {num_words} words. "
                f"Aim for this word count closely, ensuring thoroughness and detail from the context. "
                f"Expand and elaborate to reach the requested length."
            )
            logger.info(f"Detected word count request: {num_words} words. Adding strong instruction.")
        else:
            logger.info("No specific word count request detected for Q&A.")

        # --- MODIFICATION START (QA PROMPT AND RETRIEVAL ADJUSTMENTS) ---
        lower_user_query = user_query.lower()
        if "mathematically" in lower_user_query or "equation" in lower_user_query or "formula" in lower_user_query:
            current_k = SPECIALIZED_QA_RETRIEVER_K # Use higher K for math/code questions
            current_search_type = "similarity" # Prioritize all similar chunks, less diversity
            logger.info(f"Detected mathematical/equation query. Adjusting retrieval to k={current_k}, search_type='{current_search_type}'.")
            
            llm_user_input = (
                f"Answer the following question based ONLY on the provided context. "
                f"Focus specifically on the mathematical aspects, formulas, and derivations related to the question. "
                f"{word_count_instruction} " 
                f"If an explicit mathematical explanation or formula is not present, then explain the concept without mathematical detail based on the available information. "
                f"If the answer or explanation is truly not in the context at all, state 'I don't know'. "
                f"Question: {user_query}"
            )
        else: # General Q&A
            llm_user_input = (
                f"Answer the following question based ONLY on the context. "
                f"{word_count_instruction} " 
                f"If the question specifically asks for an 'example' and no explicit, detailed example is found in the context, "
                f"then instead explain how the concept (e.g., Linear Regression) works based on the available information. "
                f"If the answer or explanation is truly not in the context at all, state 'I don't know'. "
                f"Question: {user_query}"
            )
        logger.info(f"Constructed QA prompt: {llm_user_input}")
        # --- MODIFICATION END (QA PROMPT AND RETRIEVAL ADJUSTMENTS) ---
    
    # Create retriever dynamically with the determined current_k and current_search_type
    retriever = vector_store.as_retriever(search_type=current_search_type, search_kwargs={"k": current_k})

    relevant_docs = retriever.get_relevant_documents(user_query) 
    context = " ".join(doc.page_content for doc in relevant_docs)

    logger.info(f"--- User Interaction Mode: {interaction_mode} ---")
    logger.info(f"--- Original User Query: {user_query} ---")
    logger.info(f"--- Number of Relevant Docs Retrieved: {len(relevant_docs)} (k={current_k}, search_type='{current_search_type}') ---")
    if relevant_docs:
        total_context_chars = len(context)
        logger.info(f"--- Total Retrieved Context Length: {total_context_chars} characters ---")
        logger.debug(f"--- Retrieved Context (first 500 chars) ---\n{context[:500]}...\n")
        # For deeper debugging, uncomment the line below to see the full context in your terminal
        # logger.debug(f"--- Full Retrieved Context ---\n{context}\n") 
        
        if total_context_chars < DEFAULT_CHUNK_SIZE * (current_k / 2) and (interaction_mode == "Summarize" or "words" in user_query.lower()): 
             logger.warning(f"Retrieved context ({total_context_chars} chars) might be too short for a detailed/long response, even with k={current_k}. Consider a different document or a more focused query.")
    else:
        logger.warning("--- No relevant documents found for this query. ---")
        
    response = qa_chain.run(context=context, user_input=llm_user_input) 
    
    if interaction_mode == "Summarize" and response.strip().lower() == "i don't know." and relevant_docs:
        logger.warning("LLM returned 'I don't know' for summary even with retrieved context. Trying a simpler prompt.")
        fallback_llm_user_input = f"Provide a general summary of the following context. Length: {summary_length}. Context: {context}"
        response = qa_chain.run(context=context, user_input=fallback_llm_user_input)
        if response.strip().lower() == "i don't know.":
            return "I couldn't generate a summary from the provided document content, even with a simplified request."
    
    return response


if __name__ == "__main__":
    PDF_FILE_PATH = "article 1.pdf" 

    if not os.path.exists(PDF_FILE_PATH):
        logger.error(f"Error: PDF file '{PDF_FILE_PATH}' not found. "
                     "Please place it in the same directory or update the path for testing.")
    elif "OPENAI_API_KEY" not in os.environ:
         logger.error("Error: OPENAI_API_KEY environment variable not set. "
                      "Please set it before running model.py standalone.")
    else:
        logger.info("Initializing RAG model for standalone testing...")
        vector_store, qa_chain = initialize_rag_model(PDF_FILE_PATH)

        if vector_store and qa_chain:
            logger.info("RAG model initialized successfully for testing.\n")

            # Test: Explain linear regression mathematically
            question_input_math = "Explain linear regression mathematically"
            print("\n-----QA Request: Explain linear regression mathematically-----")
            print(handle_user_input(
                user_query=question_input_math, 
                vector_store=vector_store, 
                qa_chain=qa_chain, 
                interaction_mode="Question and Answer"
            ))
            
            # Test: Explain linear Regression example used in pdf (now with improved fallback)
            question_input_example = "Explain linear Regression example used in pdf"
            print("\n-----QA Request: Explain linear Regression example used in pdf-----")
            print(handle_user_input(
                user_query=question_input_example, 
                vector_store=vector_store, 
                qa_chain=qa_chain, 
                interaction_mode="Question and Answer"
            ))

            # Test: Long, Code-focused Summary (using appropriate PDF for testing this)
            print("\n-----Long, Code-focused Summary-----")
            print(handle_user_input(
                user_query="Summarize the article.", 
                vector_store=vector_store, 
                qa_chain=qa_chain, 
                interaction_mode="Summarize", 
                summary_type="Code-focused", 
                summary_length="Long (detailed)"
            ), "\n")
            
            # Test: Quiz with specific options
            print("\n-----Quiz Request (5 Hard Questions on Static Cost Model with Explanations)-----")
            print(handle_user_input(
                user_query="Generate a quiz on static cost model.",
                vector_store=vector_store, 
                qa_chain=qa_chain, 
                interaction_mode="Generate Quiz",
                num_quiz_questions=5,
                quiz_difficulty="Hard"
            ), "\n")
            
        else:
            logger.error("Failed to initialize RAG model for testing.")