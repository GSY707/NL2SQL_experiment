import os
import requests
import json
import yaml
from google import genai
from google.genai import types
from openai import OpenAI

class UnifiedLLMClient:
    def __init__(self, model_name="gpt-4o-mini", config=None):
        self.model_name = model_name
        self.config = config or {}
        self._load_keys()
        
        # Initialize OpenAI client for DeepSeek Direct
        if "deepseek" in model_name.lower() and self.deepseek_key:
             self.deepseek_client = OpenAI(api_key=self.deepseek_key, base_url="https://api.deepseek.com")
        else:
             self.deepseek_client = None

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
        """
        Generate response from system + user prompts.
        Compatible interface for strategy executors.
        
        Args:
            system_prompt: System prompt
            user_prompt: User prompt
            temperature: Temperature for generation
            
        Returns:
            Response text string
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        return self.call_chat(messages, temperature=temperature)

    def _load_keys(self):
        # Path relative to project root. Assuming this file is in src/common/
        # Project root is ../../
        base_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.join(base_dir, "../../")
        key_path = os.path.join(project_root, "keys.yaml")
        
        if os.path.exists(key_path):
            with open(key_path, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)
                self.vectorengine_key = data['api_keys'].get('vectorengine')
                self.vertex_custom_key = data['api_keys'].get('vertex_custom')
                self.deepseek_key = data['api_keys'].get('deepseek_direct')
        else:
            print("Warning: keys.yaml not found.")
            self.vectorengine_key = None
            self.vertex_custom_key = None
            self.deepseek_key = None

    def call_chat(self, messages, temperature=0.7, tools=None):
        """
        Unified chat method.
        messages: list of dict {'role': 'user'|'system'|'assistant', 'content': str}
        tools: optional list of tool definitions
        """
        if "gemini" in self.model_name.lower():
            return self._call_gemini_vertex(messages, temperature, tools)
        elif "deepseek" in self.model_name.lower():
            return self._call_deepseek_direct(messages, temperature, tools)
        else:
            return self._call_vectorengine(messages, temperature, tools)

    def _call_deepseek_direct(self, messages, temperature, tools=None):
        if not self.deepseek_client:
             raise ValueError("DeepSeek Key not found or Client init failed")
        
        kwargs = {
            "model": "deepseek-chat", # Mapping model name if needed
            "messages": messages,
            "temperature": temperature
        }
        if tools:
            kwargs["tools"] = tools
            
        response = self.deepseek_client.chat.completions.create(**kwargs)
        
        # Determine strict text return or full Object (if tools used)
        # Unified interface is tricky with tools.
        # If tools present, maybe return full message or just content?
        # For now, if tool calls exist, returning the message object/dict might be better, 
        # but let's stick to text for simple chat compatibility unless we redesign.
        # But wait, Vanna expects text usually, or handles tools internally?
        # If Vanna logic: it sends prompt -> expects SQL string.
        # If we use tools for SQL generation, the tool call args *is* the SQL (or part of it).
        
        # Simple text return:
        return response.choices[0].message.content

    def _call_vectorengine(self, messages, temperature, tools=None):
        if not self.vectorengine_key:
            raise ValueError("VectorEngine Key not found in keys.yaml")
            
        url = "https://api.vectorengine.ai/v1/responses"  # Note: Standard OpenAI endpoint usually /v1/chat/completions but tests used /v1/responses with specific format
        # Actually, based on tests, the endpoint requires "input" field and custom format
        
        # Mapping messages to vector engine format
        # Expected: {"model":..., "input": [{"role":..., "content":...}]}
        
        payload = {
            "model": self.model_name,
            "input": messages, 
            # Note: Test script used "input" and passed list of roles.
        }

        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        
        headers = {
            'Accept': 'application/json',
            'Authorization': f'Bearer {self.vectorengine_key}',
            'Content-Type': 'application/json'
        }
        
        try:
            response = requests.post(url, headers=headers, json=payload)
            response.raise_for_status()
            res_json = response.json()
            
            # Parse output based on test results: response['output'][0]['content'][0]['text']
            # or response['output'][0]['text'] depending on model?
            # GPT-4o-mini res: output[0]['content'][0]['text']
            
            return res_json['output'][0]['content'][0]['text']
            
        except Exception as e:
            print(f"VectorEngine API Error: {e}")
            if 'response' in locals():
                print(response.text)
            raise

    def _call_gemini_vertex(self, messages, temperature, tools=None):
        if not self.vertex_custom_key:
            raise ValueError("Vertex Custom Key not found in keys.yaml")
            
        # Convert messages to string or Gemini format
        # The user example used genai.Client with "vertexai=True"
        
        client = genai.Client(
            vertexai=True,
            api_key=self.vertex_custom_key
        )
        
        # Convert messages to a single prompt string or ChatSession?
        # Vanna often passes a list of messages.
        # "messages": [{"role": "system", "content": ...}, {"role": "user", "content": ...}]
        
        # Simple concat for single turn or use chat history
        # For simplicity in V1, let's just send the last user message or concat?
        # Better: use client.models.generate_content with full context if supported, 
        # or manually format.
        
        # Gemini SDK supports `contents` as list of parts.
        # It handles "user" and "model" roles. "system" should be system_instruction.
        
        system_instr = None
        gemini_contents = []
        
        for m in messages:
            if m['role'] == 'system':
                system_instr = m['content']
            elif m['role'] == 'user':
                gemini_contents.append(types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=m['content'])]
                ))
            elif m['role'] == 'assistant':
                gemini_contents.append(types.Content(
                    role="model", # Gemini uses 'model' not 'assistant'
                    parts=[types.Part.from_text(text=m['content'])]
                ))
                
        config_args = {
            'temperature': temperature,
        }
        if system_instr:
            config_args['system_instruction'] = system_instr
        if tools:
            # We need to adapt OpenAI-style tool definitions to Gemini types.Tool if possible,
            # or expect the caller to pass Gemini-compatible objects?
            # For UnifiedClient, ideally we support one format (OpenAI) and convert.
            # But converting JSON schema to Gemini Schema object is complex.
            # For now, let's assume if calling Gemini, tools might be passed as Gemini Tool objects 
            # OR we disable tools for Gemini in Vanna unless we write a converter.
            # Simpler: Allow passing raw tools object and hope SDK handles it? 
            # Google SDK `tools` arg expects `types.Tool` list.
            if isinstance(tools[0], dict) and 'function' in tools[0]:
                 # It's OpenAI format. Needs conversion. 
                 # TODO: Implement OpenAI -> Gemini tool converter.
                 pass
            else:
                 config_args['tools'] = tools

        response = client.models.generate_content(
            model=self.model_name,
            contents=gemini_contents,
            config=types.GenerateContentConfig(**config_args)
        )
        
        return response.text

# --- Vanna Integration ---
try:
    from vanna.legacy.base import VannaBase
except ImportError:
    # Fallback or Mock if vanna not installed (though we installed it)
    class VannaBase:
        pass

class GenericVannaLLM(VannaBase):
    def __init__(self, client: UnifiedLLMClient):
        self.client = client

    def system_message(self, message: str) -> dict:
        return {"role": "system", "content": message}

    def user_message(self, message: str) -> dict:
        return {"role": "user", "content": message}

    def assistant_message(self, message: str) -> dict:
        return {"role": "assistant", "content": message}

    def submit_prompt(self, prompt, **kwargs) -> str:
        # prompt is the list of messages constructed by above methods
        return self.client.call_chat(prompt)
