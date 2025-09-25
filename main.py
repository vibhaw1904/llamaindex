from llama_index.core import SimpleDirectoryReader, SummaryIndex
from llama_index.core import Settings
from custom_llm import Nugen


Settings.llm = Nugen(
    model_name="your-model-name",
    base_url="your-base-url", 
    api_key="your-api-key"
)

# define embed model
Settings.embed_model = "local:BAAI/bge-base-en-v1.5"


documents = SimpleDirectoryReader("./data").load_data()
index = SummaryIndex.from_documents(documents)

query_engine = index.as_query_engine()
response = query_engine.query("<query_text>")
print(response)