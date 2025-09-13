from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langgraph.graph import StateGraph
from langgraph.constants import END, START
from langgraph.prebuilt import create_react_agent
import os
import chromadb
from langchain.prompts import PromptTemplate
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.output_parsers import JsonOutputParser
import pandas as pd
import uuid
# Load environment variables
load_dotenv()

from pydantic import BaseModel
 

# LLM 

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.3-70b-versatile"
)


# resp = llm.invoke("How are you?")

# print(resp)

# CHROME DB
  
client = chromadb.CloudClient(
  api_key=os.getenv("CHROMA_API_KEY"),
  tenant='f6dbb7c0-39cd-4de2-be04-56bf85d27bdb',
  database='EmailGenerator'
)

df = pd.read_csv('./portfolios.csv')

client = chromadb.PersistentClient('vectorstore')
collection = None
try:
    collection = client.get_collection(name="portfolio")
except Exception :

    if collection is None:
        client.create_collection(name="portfolio")
        collection = client.get_collection(name="portfolio")

        if not collection.count():
            for _,row in df.iterrows():
                collection.add(
                    documents= row['Techstack'],
                    metadatas={'links':row['Links']},
                    ids=[str[uuid.uuidv4()]]
                )

links = collection.query(query_texts=["Experience in Python", "Expertise in React"], n_results=1)
print(links)
# chroma_client = chromadb.Client()
# collection = chroma_client.get_collection(name="my_collection")

# if collection is None:
#     try:
#         collection = chroma_client.create_collection(name="my_collection")

#         collection.add(
#         ids=["id1", "id2"],
#         documents=[
#             "This is a document about pineapple",
#             "This is a document about oranges"
#         ]
#     )

#     except Exception as ece:
#         print("Exception during creating of collection index", ece)


# results = collection.query(
#     query_texts=["This is a query document about hawaii"], # Chroma will embed this for you
#     n_results=2 # how many results to return
# )
# print(results)


loader = WebBaseLoader("https://jobs.nike.com/job/R-33460")
page_data = loader.load().pop().page_content

prompt_extract = PromptTemplate.from_template("""
                                
                                ### SCRAPPED TEXT FROM WEBSITE
                                {page_data}

                                ### INSTRUCTIONS
                                The scrapped text is from a career page of a website
                                Your job is extract job posting and return in a json format containing
                                following keys: 'role', 'experience', 'skills',  and 'description'
                                Only return valid json

                                ### VALID JSON(NO PREAMBLE)

                                """)

chain_extract = prompt_extract | llm

res =  chain_extract.invoke(input={'page_data':page_data})

json_parser = JsonOutputParser()

json_job_res = json_parser.parse(res.content)

print(json_job_res)


prompt_template = PromptTemplate.from_template(
    """
   ###JOB DESCRIPTION
   {job_description}

   ###INSTRUCTIONS
   Your an Cold Email Generator to apply for a jobs.
   Your job is write a cold email to the client regarding the job mentioned above
   in fulfulling there needs.
   Also add most relevant liks from the following {link_list}

   ###EMAIL(NO PREAMBLE)

"""
)

chain_email = prompt_template | llm
res = chain_email.invoke({
    "job_description": str(json_job_res),
    "link_list":links
})

print(res.content)