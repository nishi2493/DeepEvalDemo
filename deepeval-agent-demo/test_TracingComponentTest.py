from deepeval.contextvars import get_current_golden
from deepeval.dataset import EvaluationDataset, Golden
from deepeval.metrics import ToolCorrectnessMetric,TaskCompletionMetric

from deepeval.test_case import ToolCall
from deepeval.tracing import observe, update_current_trace

from agent_instrumented import support_agent as _support_agent


#Trace have expected and actual values
@observe(name="support_agent")
def support_agent(user_input: str) -> str:
    golden=get_current_golden()
    if golden:
        if golden.expected_tools:
            update_current_trace(expected_tools=golden.expected_tools)
        if golden.expected_output:
            update_current_trace(expected_output=golden.expected_output)

    return _support_agent(user_input)

task_completion= TaskCompletionMetric(threshold=0.5, model="gpt-4o")
tool_correctness = ToolCorrectnessMetric()

dataSet=EvaluationDataset(goldens=[
    Golden(input="Where is my order ORD-1042?",
         expected_tools=[ToolCall(name="get_order_status")]),
    Golden(input="What is refund policy for electronics?",
        expected_tools=[ToolCall(name="get_refund_policy")])
])

for golden in dataSet.evals_iterator(metrics=[tool_correctness,task_completion]):
    support_agent(golden.input)