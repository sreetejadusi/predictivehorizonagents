import pytest
from environments.workspace import ControlledWorkspace
from environments.tools import Tools

def test_mock_api_no_leakage():
    ws = ControlledWorkspace()
    ws.initialize()
    tools = Tools(ws)
    
    # Try an invalid endpoint
    res = tools.fetch_api("mock://actions/kill/99999")
    
    # Must return a valid json error, NOT raise a ToolError
    assert "Not Found" in res
    assert "404" in res
    
    ws.cleanup()

