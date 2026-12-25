####### 1. USING CHROMA WITH DEFAULT MODEL AND SETTING(NORMAL)  #########
# import chromadb

# chroma = chromadb.Client()

# zorvex_collection = chroma.create_collection(name = "Zorvex_technology")

# zorvex_collection.add(
#     ids = ["C0" , "C1" , "C2" , "C3"] ,
#     documents=[
#         "Candidates go through 5 stages: resume screening, technical round 1, technical round 2, managerial round and HR round.",

#         "Leave Policy - Earned Leave Employees earn 1.5 days of earned leave per month, which is 18 days per year. Up to 30 days of earned leave can be carried forward to the next year.",

#         "HR - Working Hours - Core working hours at Zorvex are 10 AM to 4 PM. Employees must complete 8 hours a day, and the office is open Monday to Friday.",

#         "Medical Policy - Maternity Cover - Hospitalization for childbirth is covered up to 75,000 rupees. The maternity cover starts after 9 months of service.",
#     ]
# )


# response = zorvex_collection.query(
#     query_texts = ["what are benfit of maternity leaves ?"] ,

#     n_results = 2)

# print(response["documents"])
# print(response["documents"][0][0])



# ####### 2. USING CHROMA WITH OWN EMBEDDING MODEL AND OWN CONFIGURATION(INDUSTRY LEVEL)  #########
# import os
# from dotenv import load_dotenv
# import chromadb
# from openai import OpenAI

# load_dotenv()



# Client = OpenAI(
#     base_url = os.getenv("BASE_URL"),
#     api_key = os.getenv("API_KEY")
# )

# def get_embedding(text):
#     response = Client.embeddings.create(
#         model = os.getenv("MODEL_EMBEDDING"),
#         input = text,
#     )

#     return response.data[0].embedding



# chroma = chromadb.Client()

# zorvex_collection = chroma.create_collection(
    
#     name = "Zorvex_technology",
    
#     configuration={
#         "hnsw" :{
#             "space"  : "cosine"
#         }
#     }
# )

# ids = ["C0" , "C1" , "C2" , "C3"] 

# documents = [
#         "Candidates go through 5 stages: resume screening, technical round 1, technical round 2, managerial round and HR round.",

#         "Leave Policy - Earned Leave Employees earn 1.5 days of earned leave per month, which is 18 days per year. Up to 30 days of earned leave can be carried forward to the next year.",

#         "HR - Working Hours - Core working hours at Zorvex are 10 AM to 4 PM. Employees must complete 8 hours a day, and the office is open Monday to Friday.",

#         "Medical Policy - Maternity Cover - Hospitalization for childbirth is covered up to 75,000 rupees. The maternity cover starts after 9 months of service.",
# ]

# our_embeddings = []

# for doc in documents:
#     emb = get_embedding(doc)
#     our_embeddings.append(emb)


# zorvex_collection.add(
#     ids = ids,
#     documents=documents ,
#     embeddings = our_embeddings,
# )

# user_query = "What are working period of Office?"

# query_embeddings = get_embedding(user_query)

# response = zorvex_collection.query(
#     #### 1. \Before when we use default model ###
#     # query_texts = ["what are benfit of maternity leaves ?"] ,

#     #### 2. \After when we paas our embedding to vectorDB ###
#     query_embeddings=[ query_embeddings ] , 
#     n_results = 2
# )

# print(response["documents"])
# print(response["documents"][0][0])




####### 3. USING CHROMA WITH OWN EMBEDDING MODEL AND OWN CONFIGURATION (INDUSTRY LEVEL)  #########
######## WITH LOCAL MEMORY (LOAD ,FETCH,SAVE EMBEDDING TO LOCAL)  AND FEATURE LIKE FAST UPDATION IN EMBEDDIG IF ANY CHANGE IN KB DOCUMENTS 
import os
from dotenv import load_dotenv
import chromadb
from openai import OpenAI

load_dotenv()



Client = OpenAI(
    base_url = os.getenv("BASE_URL"),
    api_key = os.getenv("API_KEY")
)

def get_embedding(text):
    response = Client.embeddings.create(
        model = os.getenv("MODEL_EMBEDDING"),
        input = text,
    )

    return response.data[0].embedding



chroma = chromadb.PersistentClient(path="./ChromaStorage")

zorvex_collection = chroma.get_or_create_collection(
    
    name = "Zorvex_technology",
    
    configuration={
        "hnsw" :{
            "space"  : "cosine"
        }
    }
)

ids = ["C0" , "C1" , "C2" , "C3"] 

documents = [
        "Candidates go through 5 stages: resume screening, technical round 1, technical round 2, managerial round and HR round.",

        "Leave Policy - Earned Leave Employees earn 1.5 days of earned leave per month, which is 18 days per year. Up to 30 days of earned leave can be carried forward to the next year.",

        "HR - Working Hours - Core working hours at Zorvex are 10 AM to 4 PM. Employees must complete 8 hours a day, and the office is open Monday to Friday.",

        "Medical Policy - Maternity Cover - Hospitalization for childbirth is covered up to 75,000 rupees. The maternity cover starts after 9 months of service.",
]

our_embeddings = []

for doc in documents:
    emb = get_embedding(doc)
    our_embeddings.append(emb)


zorvex_collection.upsert(# IT WILL UPDATE EXISTING ID DATA EMBEDDING IF EXIST , ELSE IT WILL INSERT A NEW RECORD
    ids = ids,
    documents=documents ,
    embeddings = our_embeddings,
)

user_query = "What are working period of Office?"

query_embeddings = get_embedding(user_query)

response = zorvex_collection.query(
    #### 1. \Before when we use default model ###
    # query_texts = ["what are benfit of maternity leaves ?"] ,

    #### 2. \After when we paas our embedding to vectorDB ###
    query_embeddings=[ query_embeddings ] , 
    n_results = 2
)

print(response["documents"])
print(response["documents"][0][0])
