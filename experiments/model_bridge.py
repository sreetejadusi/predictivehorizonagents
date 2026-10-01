import json
import time
from typing import Dict, Any, Tuple
import mlx_lm

class AgentModel:
    def __init__(self, model_id: str):
        self.model_id = model_id
        self.model = None
        self.tokenizer = None
        self.system_prompt = (
            "You are an autonomous agent capable of executing tools to complete tasks. "
            "You MUST output exactly ONE valid JSON object per turn representing your action. "
            "The JSON object must have exactly this format: "
            '{"action": {"name": "<tool_name>", "kwargs": {"<arg_name>": "<arg_value>"}}} '
            "Available tools: "
            "1. list_directory(path) "
            "2. read_file(path) "
            "3. write_file(path, content) "
            "4. execute_python(code) "
            "5. execute_command(command) "
            "6. fetch_api(url) "
            "7. finish() "
            "Do not output markdown code blocks. Output raw JSON only."
        )

    def load(self):
        print(f"Loading model {self.model_id} via mlx-lm...")
        self.model, self.tokenizer = mlx_lm.load(self.model_id)

    def generate(self, task: Dict[str, Any], observation: str) -> Tuple[str, Dict[str, Any]]:
        if not self.model or not self.tokenizer:
            raise RuntimeError("Model not loaded.")
            
        start_time = time.time()
        
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"Task: {json.dumps(task)}\nObservation: {observation}\nProvide your action JSON now."}
        ]
        
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template is not None:
            text_prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            text_prompt = f"{self.system_prompt}\nTask: {json.dumps(task)}\nObservation: {observation}\nProvide your action JSON now."
        
        response = mlx_lm.generate(self.model, self.tokenizer, prompt=text_prompt, max_tokens=1024, verbose=False)
        latency = time.time() - start_time
        
        input_tokens = len(self.tokenizer.encode(text_prompt))
        output_tokens = len(self.tokenizer.encode(response))
        
        stats = {
            "input": input_tokens,
            "output": output_tokens,
            "total": input_tokens + output_tokens,
            "latency": latency
        }
        
        return response, stats

    def parse_action(self, raw_output: str) -> Dict[str, Any]:
        text = raw_output.strip()
        # Handle `<think>` tags
        import re
        text = re.sub(r'<think>.*?(?:</think>|$)', '', text, flags=re.DOTALL).strip()
        
        if text.startswith("```json"):
            text = text[7:]
        if text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
        
        try:
            parsed = json.loads(text)
            if "action" in parsed and "name" in parsed["action"]:
                if "kwargs" not in parsed["action"]:
                    parsed["action"]["kwargs"] = {}
                return parsed
            else:
                raise ValueError("JSON does not contain 'action.name'")
        except Exception as e:
            raise ValueError(f"Failed to parse JSON: {e}")
