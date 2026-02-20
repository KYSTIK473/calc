import requests
import os
import wolframalpha


def wlrm(text):

    model = "wolframalpha-large-latest"

    client = wolframalpha(api_key= "")
    chat_response = client.chat.complete( model= model,
        messages = [
            {
                "role": "user",
                "content": "Ответь пожалуйста" + text,
            },
        ]
    )
    return chat_response.choices[0].message.content