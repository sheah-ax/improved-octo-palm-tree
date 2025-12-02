# import requests
# from openai import OpenAI
# import os
# def get_completion(prompt, model="llama3.2:latest", temperature=0):
#     url = f"http://localhost:11434/api/chat"
#     payload = {
#         "model": model,
#         "messages": [{"role": "user", "content": prompt}],
#         "options": {"temperature": temperature},
#         "stream": False
#     }
#     resp = requests.post(url, json=payload, timeout=120)
#     resp.raise_for_status()
#     data = resp.json()  # 拿到大模型返回的结果
#     # Ollama /api/chat 的返回结构：{"message": {"role":"assistant","content":"..."} , ...}
#     return data["message"]["content"]
#
# def get_completion_by_deepseek(prompt,model="deepseek-chat",temperature=0):
#     client = OpenAI(api_key=os.getenv("K"), base_url="https://api.deepseek.com")
#     response =client.chat.completions.create(
#         model=model,
#         messages=[{'role': 'user', 'content': prompt}],
#         temperature=temperature
#     )
#     return  response.choices[0].message.content


import requests
import os
from openai import OpenAI


class CompletionTools:
    def __init__(self, prompt, temperature=0):
        self.prompt = prompt
        self.temperature = temperature

    def get_completion(self, model="llama3.2:latest"):
        url = f"http://localhost:11434/api/chat"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": self.prompt}],
            "options": {"temperature": self.temperature},
            "stream": False
        }
        resp = requests.post(url, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()  # 拿到大模型返回的结果
        # Ollama /api/chat 的返回结构：{"message": {"role":"assistant","content":"..."} , ...}
        return data["message"]["content"]

    def get_completion_by_deepseek(self):
        client = OpenAI(api_key=os.getenv('K'), base_url="https://api.deepseek.com")
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": self.prompt}],  # type: ignore[arg-type]
            temperature=self.temperature
        )
        return response.choices[0].message.content

    def get_completion_by_openai(self, model="gpt-4o-mini"):
        client = OpenAI()
        response = client.responses.create(
            model=model,
            input=self.prompt,
            temperature=self.temperature
        )
        return response.output_text
