# travel_agent/workflow.py
"""Workflow graph for the smart travel planner.

Uses ADK 2.0's graph API:
- FunctionNode for pure Python callables
- Edge to wire outputs to inputs
- RequestInput for the human‑in‑the‑loop step
"""

from typing import List, Dict, Any

from google.adk.workflows import Workflow, FunctionNode, Edge, RequestInput

from . import tools


def build_workflow() -> Workflow:
    """Construct and return the workflow graph.

    Pipeline:
    1️⃣ parse_request(message) → (days, budget)
    2️⃣ generate_itinerary(days, budget) → itineraries (list of dicts)
    3️⃣ present_options(itineraries) → prompt_text (str) → **RequestInput**
    4️⃣ decide_selection(user_reply, itineraries) → selected_itinerary (dict)
    """

    # -----------------------------------------------------------------
    # Nodes – each wraps a pure function from tools.py
    # -----------------------------------------------------------------
    parse_node = FunctionNode(
        name="parse_request",
        func=tools.parse_request,
        # Expected signature: (message: str) -> (int, float)
    )

    generate_node = FunctionNode(
        name="generate_itinerary",
        func=tools.generate_itinerary,
        # Signature: (days: int, budget: float) -> List[Dict]
    )

    present_node = FunctionNode(
        name="present_options",
        func=tools.present_options,
        # Signature: (itineraries: List[Dict]) -> str
    )

    decide_node = FunctionNode(
        name="decide_selection",
        func=tools.decide_selection,
        # Signature: (user_reply: str, itineraries: List[Dict]) -> Dict
    )

    # -----------------------------------------------------------------
    # Human‑in‑the‑loop step – shows options and waits for reply
    # -----------------------------------------------------------------
    request_input = RequestInput(
        name="user_approval",
        prompt="{{input}}",  # placeholder that will be filled by present_options output
        # The result of this node will be a string containing the user's reply.
    )

    # -----------------------------------------------------------------
    # Build the workflow and wire edges
    # -----------------------------------------------------------------
    wf = Workflow(name="travel_planner_workflow")

    # Add nodes
    wf.add_node(parse_node)
    wf.add_node(generate_node)
    wf.add_node(present_node)
    wf.add_node(request_input)
    wf.add_node(decide_node)

    # Edges – data flow
    # parse_request -> generate_itinerary (days, budget)
    wf.add_edge(Edge(source=parse_node, target=generate_node))

    # generate_itinerary -> present_options (itineraries list)
    wf.add_edge(Edge(source=generate_node, target=present_node))

    # present_options -> RequestInput (prompt text)
    wf.add_edge(Edge(source=present_node, target=request_input))

    # RequestInput (user reply) + itineraries -> decide_selection
    # We need to feed both the user reply and the original itineraries.
    # ADK allows multiple inputs; we connect the itineraries edge again.
    wf.add_edge(Edge(source=present_node, target=decide_node))
    wf.add_edge(Edge(source=request_input, target=decide_node))

    # The final output of the workflow is the selected itinerary dict.
    wf.set_output(decide_node)

    return wf
