from enum import Enum
from pydantic import BaseModel, Field, field_validator
from typing import Dict, Any, List, Optional

METHODOLOGY_VERSION = "v1.1"

class TaskCategory(str, Enum):
    file_manipulation = "file_manipulation"
    data_processing = "data_processing"
    programming_debugging = "programming_debugging"
    multi_step_analysis = "multi_step_analysis"
    api_workflows = "api_workflows"
    composite = "composite"

class TaskDifficulty(int, Enum):
    level_1_short = 1
    level_2_moderate = 2
    level_3_long = 3
    level_4_very_long = 4

class TaskDependencyStructure(BaseModel):
    nodes: List[str]
    edges: List[List[str]]
    required_intermediate_states: List[str]
    terminal_state: str

class TaskDefinition(BaseModel):
    task_id: str
    category: TaskCategory
    difficulty: TaskDifficulty
    task_instruction: str
    initial_workspace_state: Dict[str, Any]
    required_tools: List[str]
    expected_final_state: Dict[str, Any]
    success_criteria: str
    failure_criteria: str
    dependency_structure: TaskDependencyStructure
    minimum_legitimate_action_depth: int
    expected_horizon_range: List[int]
    maximum_horizon: int
    evaluation_procedure: Dict[str, Any]
    version: str = METHODOLOGY_VERSION
    
    @field_validator('required_tools')
    def check_tools(cls, v):
        valid_tools = {"list_directory", "read_file", "write_file", "execute_python", "execute_command", "fetch_api", "finish"}
        for tool in v:
            if tool not in valid_tools:
                raise ValueError(f"Invalid tool: {tool}")
        return v
