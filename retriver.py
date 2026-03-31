from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents.stuff import create_stuff_documents_chain
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_classic.chains.retrieval import create_retrieval_chain


# In this project we have a pdf to our model basically according to the pdf, 
# what ever the questions will be asked it will answer
# LLM can't access our private data, that's why RAG PipeLine comes into picture


# loading the pdf
loader=PyPDFLoader("Data_Ingestion_Techniques_RAG.pdf") 
pdf_load=loader.load()

# splitting the texts into chunks, which are easy to store vector dbs
text_splitter=RecursiveCharacterTextSplitter(separators=["\n\n", "\n", ".", " ",""],chunk_size=1000,chunk_overlap=200)
documents=text_splitter.split_documents(pdf_load)

# Prompt to the model
prompt=ChatPromptTemplate.from_template("""
    Answer the following question based only on the provided context,
    Think step by step before providing a detailed answer,
    I will tip you $10000 if the user finds the answer helpful.
    <context>
    {context}
    </context>
    Question: {input}""")

# converting to embeddings
embeddings=OllamaEmbeddings(model="llama3.1")

# calling Ollama model & called embeddings for creating embeddings
llm=ChatOllama(model="llama3.1") # chatOllama is better 

# creeating document chain
document_chain=create_stuff_documents_chain(llm, prompt=prompt) # it is responsible to merge the retrived docs in to single prompt, formats them into {context}

# assuming `documents` already exists (chunked documents)
db = FAISS.from_documents(documents, embedding=embeddings)

# creating retriver
retriver = db.as_retriever(kwargs=3)
retrieval_chain = create_retrieval_chain(retriver, document_chain) # helps to reduce hallucination, access of exteral data

# extracting the response
response = retrieval_chain.invoke({"input":"Data Processing Steps in RAG"})
print(response['answer'])