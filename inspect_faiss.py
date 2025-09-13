import os

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings  # or whatever embeddings class you used

load_dotenv()

# reload the vectorstore
embeddings = OpenAIEmbeddings()  # same embeddings class you used originally
vectorstore = FAISS.load_local("faiss_index_react", embeddings, allow_dangerous_deserialization=True)

# Check how many items are stored
print("*** Number of vectors:", vectorstore.index.ntotal)

# Access the stored documents
docs = vectorstore.docstore._dict  # internal dict mapping IDs -> Document objects
print("\n*** Let's see what is inside in the first 2 vectors...\n")
for k, v in list(docs.items())[:2]:  # preview 
    print(f"ID: {k}\n\nContent: {v.page_content}\n\nMetadata: {v.metadata}\n\n")

print("\n\n*** Next we run run similarity searches for top 3 elements for \"react components\" query...\n")
results = vectorstore.similarity_search("react components", k=3)
for r in results:
    print("\nContent:\n", r.page_content)
    print("\nMetadata:\n", r.metadata)
    print("\nNEXT...\n")
