import json
import os
import re
import time
from typing import Dict, Any, Tuple, Optional


class AgentModel:
    """Hugging Face Transformers bridge for genuine Qwen2.5-7B-Instruct execution.

    Designed for GPU execution on environments like Kaggle (T4/P100).
    Imports PyTorch and Transformers lazily to allow lightweight local testing
    and configuration validation on systems without CUDA/PyTorch installed.
    """

    def __init__(self, model_id: str = "Qwen/Qwen2.5-7B-Instruct", *args, **kwargs):
        self.model_id = model_id
        self.quantization = kwargs.get("quantization")
        self.seed = kwargs.get("seed")
        self.model = None
        self.tokenizer = None
        self.is_loaded = False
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

    def load(
        self,
        device: Optional[str] = None,
        load_in_4bit: bool = True,
        torch_dtype: Optional[Any] = None
    ):
        """Loads the tokenizer and model onto GPU/CPU using Transformers.

        On Kaggle GPU (T4 / P100), load_in_4bit=True uses BitsAndBytes NF4 quantization
        to fit the 7B model into ~4.5 GB VRAM, leaving ample memory for KV cache.
        """
        print(f"Loading model '{self.model_id}' via Hugging Face Transformers...")
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:
            raise RuntimeError(
                f"Required deep learning libraries not found ({e}). "
                "Ensure torch and transformers are installed in your execution runtime (e.g. Kaggle GPU)."
            )

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            trust_remote_code=True
        )

        quantization_config = None
        if load_in_4bit and torch.cuda.is_available():
            try:
                from transformers import BitsAndBytesConfig
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True
                )
                print("BitsAndBytes 4-bit NF4 quantization enabled.")
            except Exception as bnb_err:
                print(f"[Warning] BitsAndBytesConfig unavailable ({bnb_err}). Loading in standard precision.")
                quantization_config = None

        target_dtype = torch_dtype
        if target_dtype is None:
            target_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        load_kwargs = {
            "trust_remote_code": True,
            "device_map": device or "auto"
        }
        if quantization_config is not None:
            load_kwargs["quantization_config"] = quantization_config
            load_kwargs["torch_dtype"] = torch.float16
        else:
            load_kwargs["torch_dtype"] = target_dtype

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            **load_kwargs
        )
        self.is_loaded = True
        print(f"Model '{self.model_id}' loaded successfully on device: {getattr(self.model, 'device', 'unknown')}")

    def generate(
        self,
        task: Dict[str, Any],
        observation: str,
        do_sample: bool = False,
        temperature: float = 0.7,
        max_new_tokens: int = 512
    ) -> Tuple[str, Dict[str, Any]]:
        """Generates the next action from the model given the task and current observation."""
        if not self.is_loaded or self.model is None or self.tokenizer is None:
            raise RuntimeError("Model is not loaded. Call load() before generate().")

        import torch

        start_time = time.time()

        if isinstance(task, dict):
            task_desc = task.get("task_instruction") or task.get("instruction") or json.dumps(task)
        else:
            task_desc = str(task)

        messages = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": f"Task: {task_desc}\nObservation: {observation}\nProvide your action JSON now."
            }
        ]

        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template is not None:
            text_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
        else:
            text_prompt = f"{self.system_prompt}\n\nUser: Task: {task_desc}\nObservation: {observation}\nProvide your action JSON now.\n\nAssistant:"

        inputs = self.tokenizer(text_prompt, return_tensors="pt").to(self.model.device)
        input_tokens = int(inputs["input_ids"].shape[1])

        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.eos_token_id
        }
        if do_sample:
            gen_kwargs["temperature"] = max(0.01, temperature)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                **gen_kwargs
            )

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
        """Parses model text response into a structured action dictionary.

        Strips thinking tags (<think>...</think>), markdown code blocks,
        and uses brace matching to extract the first valid JSON object.
        """
        text = raw_output.strip()

        # 1. Strip thinking tags (common in reasoning models / Qwen thinking tags)
        text = re.sub(r'<think>.*?(?:</think>|$)', '', text, flags=re.DOTALL).strip()

        # 2. Strip markdown fences
        if text.startswith("```json"):
            text = text[7:]
        elif text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

        # 3. Find first complete JSON object via balanced brace matching
        start_idx = text.find('{')
        if start_idx == -1:
            raise ValueError(f"No JSON object found in output: '{raw_output[:100]}...'")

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
            json_str = text[start_idx:end_idx + 1]
        else:
            json_str = text[start_idx:]

        try:
            parsed = json.loads(json_str)
        except Exception as e:
            raise ValueError(f"Failed to parse JSON string '{json_str[:100]}...': {e}")

        # 4. Standardize action structure
        if not isinstance(parsed, dict):
            raise ValueError(f"Parsed JSON is not a dictionary: {parsed}")

        if "action" in parsed:
            action_body = parsed["action"]
            if isinstance(action_body, str):
                return {"action": {"name": action_body, "kwargs": {}}}
            if isinstance(action_body, dict) and "name" in action_body:
                if "kwargs" not in action_body or not isinstance(action_body["kwargs"], dict):
                    action_body["kwargs"] = {}
                return parsed
            raise ValueError(f"Invalid 'action' field in parsed JSON: {action_body}")

        if "name" in parsed:
            # Flat format: {"name": "...", "kwargs": {...}}
            kwargs = parsed.get("kwargs", {})
            if not isinstance(kwargs, dict):
                kwargs = {}
            return {"action": {"name": parsed["name"], "kwargs": kwargs}}

        raise ValueError(f"JSON does not contain recognized action schema: {parsed}")


class MockAgentModel:
    """Mock agent model providing deterministic responses for local preflight testing."""

    def __init__(self, model_id: str = "mock-qwen-7b", default_tool: str = "finish"):
        self.model_id = model_id
        self.default_tool = default_tool
        self.is_loaded = True

    def load(self, *args, **kwargs):
        self.is_loaded = True

    def generate(self, task: Dict[str, Any], observation: str, do_sample: bool = False, temperature: float = 0.7) -> Tuple[str, Dict[str, Any]]:
        raw = f'{{"action": {{"name": "{self.default_tool}", "kwargs": {{}}}}}}'
        stats = {"input": 45, "output": 10, "total": 55, "latency": 0.005}
        return raw, stats

    def parse_action(self, text: str) -> Dict[str, Any]:
        return json.loads(text)

