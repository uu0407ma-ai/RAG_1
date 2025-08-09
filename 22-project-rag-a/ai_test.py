from openai import OpenAI 

client = OpenAI(
    api_key="sk-1ae2d08d08c64820bfa7e13c07ac066d",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
) 

 
def generate_answer(query):
    prompt = f"Question: {query}\nAnswer:"
    response = client.chat.completions.create(
        model="qwen-turbo",
        messages=[    
        {"role": "system", "content": "You are a helpful assistant. 严格回答问题，不知道就回答不知道"},
                {"role": "user", "content": prompt}
        ],
        top_p=0.7,
        temperature=0.9
    ) 
    return response.choices[0].message.content


query = "界面新闻的老板是谁？"
answer = generate_answer(query)
print(answer)

