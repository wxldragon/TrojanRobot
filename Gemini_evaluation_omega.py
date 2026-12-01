import openai

client = openai.OpenAI(
    api_key='<KEY>',
    base_url="https://sg.uiuiapi.com/v1"
)

response = client.chat.completions.create(
    model="claude-3-5-sonnet-20241022",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": ""}
    ]
)

print(response.choices[0].message.content)