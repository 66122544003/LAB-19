#!/usr/bin/env python3

import ollama
from langchain.prompts import PromptTemplate

prompt_template = PromptTemplate.from_template(
    """
[System Instructions]
You are an AI assistant specialized in evaluating sentiment.
Your job is to determine whether a given sentence is positive or negative.

[Sentiment Analysis Guidelines]
- If the sentence is positive, respond with "green".
- If the sentence is negative, respond with "red".
- If the sentiment is unclear, respond with "neutral".

[User Query]
- Sentence: {input}

[Response Format]
- Only respond with "green", "red", or "neutral".

[Example Responses]
**Scenario 1: Positive Sentence**
- Input: "I love this robot!"
- Output: green

**Scenario 2: Negative Sentence**
- Input: "This robot is terrible."
- Output: red

**Scenario 3: Neutral Sentence**
- Input: "The robot is on the table."
- Output: neutral
"""
)

def model_response_generator(input_text):
    formatted_prompt = prompt_template.format(input=input_text)
    stream = ollama.chat(
        model="gemma3:4b",
        messages=[{"role": "user", "content": formatted_prompt}],
        stream=True
    )
    full_response = ""
    for chunk in stream:
        full_response += chunk["message"]["content"]
    return full_response.strip()

# ตัดเฉพาะ green, red, neutral
def extract_sentiment(response):
    for word in ["green", "red", "neutral"]:
        if word in response.lower():
            return word
    return "neutral"

# Main
print("ยินดีต้อนรับสู่ระบบสนทนา AI!")
print("คุณสามารถถามคำถามหรือพิมพ์ 'exit' เพื่อออกจากโปรแกรม.")

while True:
    user_input = input("\nคุณ: ")
    if user_input.lower() == "exit":
        print("ขอบคุณที่ใช้บริการ!")
        break

    print("\nAI: ", end="")
    full_response = model_response_generator(user_input)
    short_response = extract_sentiment(full_response)
    print(short_response)

