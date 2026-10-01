import pytest
import os
from pydantic import ValidationError
from configs.task_schema import TaskCategory, TaskDifficulty, TaskDefinition, METHODOLOGY_VERSION, StructuralDifficultyProperties, TaskRegistry
from environments.workspace import ControlledWorkspace

def get_valid_task_dict():
    return {
        "task_id": "test_1",
        "category": "file_manipulation",
        "difficulty": 1,
        "structural_difficulty_properties": {
            "planned_minimum_action_count": 1,
            "number_of_dependent_subtasks": 1,
            "number_of_required_tool_interactions": 1,
            "number_of_environment_state_transitions": 1,
            "number_of_information_dependencies": 1,
            "verification_requirements": "none",
            "number_of_distinct_tools_required": 1
        },
        "task_instruction": "do something",
        "initial_environment": {},
        "required_tools": ["read_file"],
        "expected_final_state": {},
        "success_criteria": "done",
        "failure_criteria": "not done",
        "maximum_horizon": 5,
        "evaluation_procedure": {}
    }

def test_1_phase2_workspace_selected():
    ws = ControlledWorkspace()
    assert hasattr(ws, 'initialize')
    assert hasattr(ws, 'reset')

def test_2_seven_tools_configured():
    data = get_valid_task_dict()
    data["required_tools"] = ["invalid_tool"]
    with pytest.raises(ValidationError):
        TaskDefinition(**data)
        
    data["required_tools"] = ["list_directory", "read_file", "write_file", "execute_python", "execute_command", "fetch_api", "finish"]
    task = TaskDefinition(**data)
    assert len(task.required_tools) == 7

def test_3_six_categories_exist():
    categories = [e.value for e in TaskCategory]
    assert len(categories) == 6
    assert "file_manipulation" in categories
    assert "composite" in categories

def test_4_category_description():
    assert TaskCategory.multi_step_analysis.name == "multi_step_analysis"

def test_5_four_difficulty_levels():
    levels = [e.value for e in TaskDifficulty]
    assert len(levels) == 4
    assert 1 in levels and 4 in levels

def test_6_difficulty_criteria():
    props = StructuralDifficultyProperties(
        planned_minimum_action_count=1,
        number_of_dependent_subtasks=1,
        number_of_required_tool_interactions=1,
        number_of_environment_state_transitions=1,
        number_of_information_dependencies=1,
        verification_requirements="none",
        number_of_distinct_tools_required=1
    )
    assert props is not None

def test_7_difficulty_independent():
    assert "model_performance" not in StructuralDifficultyProperties.model_fields
    assert "success_rate" not in StructuralDifficultyProperties.model_fields

def test_8_schema_mandatory_fields():
    with pytest.raises(ValidationError):
        TaskDefinition(task_id="t1") # missing mandatory fields

def test_9_category_validation():
    with pytest.raises(ValidationError):
        data = get_valid_task_dict()
        data["category"] = "invalid_category"
        TaskDefinition(**data)

def test_10_difficulty_validation():
    with pytest.raises(ValidationError):
        data = get_valid_task_dict()
        data["difficulty"] = 5
        TaskDefinition(**data)

def test_11_unique_task_ids():
    registry = TaskRegistry()
    t1 = TaskDefinition(**get_valid_task_dict())
    registry.add_task(t1)
    with pytest.raises(ValueError, match="must be unique"):
        registry.add_task(t1)

def test_12_task_versioning():
    data = get_valid_task_dict()
    task = TaskDefinition(**data)
    assert task.version == "v1.0"

def test_13_no_tasks_generated():
    for cat in [e.value for e in TaskCategory]:
        path = f"tasks/{cat}"
        assert os.path.exists(path)
        # Should only contain .gitkeep
        files = os.listdir(path)
        assert len(files) == 1
        assert files[0] == ".gitkeep"
