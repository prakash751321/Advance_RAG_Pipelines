from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.tools import create_retriever_tool
from langsmith import Client


# WikipediaQueryRun tool is used by llm model/ llm agents to query(search) in the wikipedia
# WikipediaAPIWrapper is used by developers, it returns text results
# WebBaseLoader is used to extract data from a web page
# FAISS is a vector store

api_wrapper = WikipediaAPIWrapper(  # it will connect to the wikipedia 
    top_k_results=1, # this parameter will return top 1st result
    doc_content_chars_max=250   # it limits the content chars to 250(To reduce token cost, context window size, )
    )
api_tool = WikipediaQueryRun(
    api_wrapper=api_wrapper # it wraps the WikipediaAPIWrapper into tool so that AI agents can use
    )

# RETRIEVING DATA FROM SPECIFIC WEB PAGE
loader = WebBaseLoader("https://docs.langchain.com/langsmith/home")
docs = loader.load()
documents = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
vector_db = FAISS.from_documents(documents, OllamaEmbeddings(model="llama3.1"))
retriever = vector_db.as_retriever()

# creating a retriever tool to retrieve 
retrieval_tool = create_retriever_tool(retriever, "langsmith search", "Search for information aboutlangsmith. For any questions about LangSmith, you must use this tool. ")
# print(retrieval_tool.name)

client = Client()
prompt = client.pull_prompt("pvbang/rag-prompt-ollama")
print(prompt)