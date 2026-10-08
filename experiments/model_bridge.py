import json
import time
from typing import Dict, Any, Tuple
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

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
        print(f"Loading model {self.model_id} via Hugging Face Transformers...")
        from transformers import BitsAndBytesConfig
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        
        quantization_config = BitsAndBytesConfig(load_in_4bit=True)
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            device_map="auto",
            quantization_config=quantization_config,
            torch_dtype=torch.float16,
        )

    def generate(self, task: Dict[str, Any], observation: str, do_sample: bool = False, temperature: float = 1.0) -> Tuple[str, Dict[str, Any]]:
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
        
        inputs = self.tokenizer(text_prompt, return_tensors="pt").to(self.model.device)
        input_tokens = inputs["input_ids"].shape[1]
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=1024,
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
        # Extract only the generated tokens
        generated_ids = outputs[0][input_tokens:]
        response = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        latency = time.time() - start_time
        
        output_tokens = len(generated_ids)
        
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
        
        # Brace counting to find the first complete JSON object
        import json
        start_idx = text.find('{')
        if start_idx == -1:
            raise ValueError("No JSON object found")
            
        brace_count = 0
        in_string = False
        escape = False
        end_idx = -1
        
        for i in range(start_idx, len(text)):
            c = text[i]
            if escape:
                escape = False
                continue
            if c == '\\':
                escape = True
                continue
            if c == '"':
                in_string = not in_string
                continue
                
            if not in_string:
                if c == '{':
                    brace_count += 1
                elif c == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        end_idx = i
                        break
                        
        if end_idx != -1:
            json_str = text[start_idx:end_idx+1]
        else:
            # Fallback
            json_str = text
            
        try:
            parsed = json.loads(json_str)
            if "action" in parsed and "name" in parsed["action"]:
                if "kwargs" not in parsed["action"]:
                    parsed["action"]["kwargs"] = {}
                return parsed
            else:
                raise ValueError("JSON does not contain 'action.name'")
        except Exception as e:
            raise ValueError(f"Failed to parse JSON: {e}")