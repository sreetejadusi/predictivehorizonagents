from pydantic import BaseModel, Field
from typing import Dict, Any, Optional

class ExperimentConfig(BaseModel):
    model: str = "qwen3-8b"
    model_parameters: Dict[str, Any] = Field(default_factory=dict)
    temperature: float = 0.7
    seed: Optional[int] = 42
    execution_budget: int = 10
    timeout: int = 300
    tool_configuration: Dict[str, Any] = Field(default_factory=dict)
    workspace_template: Optional[str] = None
    task_source: str = "tasks.json"
    evaluator_configuration: Dict[str, Any] = Field(default_factory=dict)
    output_dir: str = "results"
