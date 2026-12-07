import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
my_api_key=os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("API key kaha hai")

client=Groq(api_key=my_api_key)
model=os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")

# step1
knowledge_base={
    "age":"the age of pratyush is 25 years",
    "net worth":"the net worth is 3000"
}
# step2 retrieval
def retrieve_info(question):
    question=question.lower()
    if "age" in question:
        return knowledge_base["age"]
    elif "net worth" in question:
        return knowledge_base["net worth"] 
    else:
        return None

def ask_llm(question):
    context=retrieve_info(question)

    sys_prompt=f"""answer in one line only. ANSWER only based on this context. do not hallucinate. Context:{context}"""
    system_message={
        "role":"system",
        "content":sys_prompt
    }
    message={
        "role":"user",
        "content":question
    }
    messages=[system_message,message]
    response=client.chat.completions.create(model=model,messages=messages)
    answer=response.choices[0].message.content
    return answer

# question="do you know padho with pratyush"
question="how old is pratyush?"

print(ask_llm(question=question))