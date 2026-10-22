from typing import Dict, Any, Optional

try:
    from pydantic import BaseModel, Field
except ImportError:
    # Graceful fallback when pydantic is not installed in local environment
    class BaseModel:
        def __init__(self, **kwargs):
            # Populate class-level attribute defaults
            for k, v in self.__class__.__dict__.items():
                if not k.startswith("_") and not callable(v):
                    setattr(self, k, v() if callable(v) else v)
            for k, v in kwargs.items():
                setattr(self, k, v)

        def dict(self):
            return {k: getattr(self, k) for k in dir(self) if not k.startswith("_") and not callable(getattr(self, k))}

    def Field(default_factory=None, default=None):
        if default_factory is not None:
            return default_factory()
        return default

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
    # Supervisory Controller Configuration (Phase 7.5)
    supervisory_control: bool = False
    controller_type: Optional[str] = None  # e.g., "risk_gated"
    controller_configuration: Dict[str, Any] = Field(default_factory=dict)
