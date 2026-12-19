import json
import requests

class OllamaClient:
    def __init__(self, url, model):
        self.url = url.rstrip('/')
        self.model = model

    def ask_json(self, system, user):
        response = requests.post(
            f'{self.url}/api/chat',
            json={'model': self.model, 'stream': False, 'format': 'json',
                  'options': {'temperature': 0},
                  'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]},
            timeout=120,
        )
        response.raise_for_status()
        return json.loads(response.json()['message']['content'])
