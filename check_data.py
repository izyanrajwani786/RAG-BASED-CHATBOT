from langchain_community.document_loaders import PyPDFDirectoryLoader

DATA_PATH = "data"

loader = PyPDFDirectoryLoader(DATA_PATH)
documents = loader.load()

print("Total pages loaded:", len(documents))

for i, doc in enumerate(documents[:5]):
    print("\n--- PAGE", i + 1, "---")
    print("Source:", doc.metadata)
    print(doc.page_content[:1000])