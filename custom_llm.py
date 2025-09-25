from typing import Optional, List, Mapping, Any
import requests
import json

from llama_index.core.llms import (
    CustomLLM,
    CompletionResponse,
    CompletionResponseGen,
    LLMMetadata,
)
from llama_index.core.llms.callbacks import llm_completion_callback


class Nugen(CustomLLM):
    context_window: int = 3900
    num_output: int = 256
    model_name: str = ""
    base_url: str = ""
    api_key: str = ""

    def __init__(
        self,
        model_name: str,
        base_url: str,
        api_key: str,
        context_window: int = 3900,
        num_output: int = 256,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.model_name = model_name
        self.base_url = base_url
        self.api_key = api_key
        self.context_window = context_window
        self.num_output = num_output

    @property
    def metadata(self) -> LLMMetadata:
        """Get LLM metadata."""
        return LLMMetadata(
            context_window=self.context_window,
            num_output=self.num_output,
            model_name=self.model_name,
        )

    @llm_completion_callback()
    def complete(self, prompt: str, **kwargs: Any) -> CompletionResponse:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        
        data = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.num_output,
        }
        
        try:
            response = requests.post(
                f"{self.base_url}/api/v3/chat/completions",
                headers=headers,
                json=data,
                timeout=30
            )
            response.raise_for_status()
            
            result = response.json()
            text = result["choices"][0]["message"]["content"]
            return CompletionResponse(text=text)
            
        except Exception as e:
            return CompletionResponse(text=f"Error: {str(e)}")

    @llm_completion_callback()
    def stream_complete(
        self, prompt: str, **kwargs: Any
    ) -> CompletionResponseGen:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        
        data = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.num_output,
            "stream": True,
        }
        
        try:
            response = requests.post(
                f"{self.base_url}/api/v3/chat/completions",
                headers=headers,
                json=data,
                stream=True,
                timeout=30
            )
            response.raise_for_status()
            
            full_response = ""
            for line in response.iter_lines():
                if line:
                    line = line.decode('utf-8')
                    if line.startswith('data: '):
                        line = line[6:]
                        if line.strip() == '[DONE]':
                            break
                        try:
                            chunk = json.loads(line)
                            if 'choices' in chunk and len(chunk['choices']) > 0:
                                delta = chunk['choices'][0].get('delta', {})
                                if 'content' in delta:
                                    token = delta['content']
                                    full_response += token
                                    yield CompletionResponse(text=full_response, delta=token)
                        except json.JSONDecodeError:
                            continue
                            
        except Exception as e:
            yield CompletionResponse(text=f"Error: {str(e)}")