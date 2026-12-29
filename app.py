import streamlit as st
from google import genai
from google.genai import types

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="DecisionMate AI",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 DecisionMate AI")
st.subheader("Your Intelligent Decision-Making Companion")

st.write(
    "Make complex decisions using AI-powered reasoning, "
    "weighted evaluation and risk analysis."
)

# ---------------- API CONFIG ----------------

try:
    api_key = st.secrets["GEMINI_API_KEY"]
except Exception:
    st.error("Gemini API key is missing. Configure it in Streamlit Secrets.")
    st.stop()

client = genai.Client(api_key=api_key)

MODEL = "gemini-2.5-flash"


# ---------------- TOOL 1: SCORING ----------------

def score_options(options, criteria, ratings):

    total_weight = sum(item["weight"] for item in criteria)

    if total_weight <= 0:
        return {"error": "Invalid criteria weights"}

    results = {}

    for option in options:

        score = 0

        for criterion in criteria:

            name = criterion["name"]
            weight = criterion["weight"]

            rating = ratings.get(option, {}).get(name, 5)

            rating = max(1, min(10, float(rating)))

            score += rating * weight

        results[option] = round(score / total_weight, 2)

    return results


# ---------------- TOOL 2: RISK ANALYSIS ----------------

def analyze_risks(risks):

    results = []

    for risk in risks:

        severity = risk.get("severity", "Medium")

        if severity not in ["Low", "Medium", "High"]:
            severity = "Medium"

        results.append({
            "alternative": risk.get("alternative", "Unknown"),
            "risk": risk.get("risk", "Unspecified"),
            "severity": severity
        })

    return results


# ---------------- TOOL DECLARATIONS ----------------

tool_declarations = [
    types.FunctionDeclaration(
        name="score_options",
        description="Calculate weighted decision scores for alternatives.",
        parameters={
            "type": "OBJECT",
            "properties": {
                "options": {
                    "type": "ARRAY",
                    "items": {"type": "STRING"}
                },
                "criteria": {
                    "type": "ARRAY",
                    "items": {
                        "type": "OBJECT",
                        "properties": {
                            "name": {"type": "STRING"},
                            "weight": {"type": "NUMBER"}
                        },
                        "required": ["name", "weight"]
                    }
                },
                "ratings": {
                    "type": "OBJECT",
                    "properties": {},
                    "additionalProperties": {
                        "type": "OBJECT",
                        "properties": {},
                        "additionalProperties": {
                            "type": "NUMBER"
                        }
                    }
                }
            },
            "required": ["options", "criteria", "ratings"]
        }
    ),

    types.FunctionDeclaration(
        name="analyze_risks",
        description="Identify and categorize risks for each alternative.",
        parameters={
            "type": "OBJECT",
            "properties": {
                "risks": {
                    "type": "ARRAY",
                    "items": {
                        "type": "OBJECT",
                        "properties": {
                            "alternative": {"type": "STRING"},
                            "risk": {"type": "STRING"},
                            "severity": {
                                "type": "STRING",
                                "enum": ["Low", "Medium", "High"]
                            }
                        },
                        "required": [
                            "alternative",
                            "risk",
                            "severity"
                        ]
                    }
                }
            },
            "required": ["risks"]
        }
    )
]


# ---------------- TOOL EXECUTION ----------------

def execute_tool(name, args):

    if name == "score_options":
        return score_options(**args)

    if name == "analyze_risks":
        return analyze_risks(**args)

    return {"error": "Unknown tool: " + name}


# ---------------- AGENT ----------------

def run_agent(decision, options, priorities, constraints):

    prompt = f"""
You are DecisionMate, an intelligent decision-making agent.

USER DECISION:
{decision}

AVAILABLE ALTERNATIVES:
{options}

USER PRIORITIES:
{priorities}

USER CONSTRAINTS:
{constraints}

YOUR TASK:

1. Understand the user's decision.
2. Identify relevant decision criteria.
3. Assign positive weights to criteria. Weights must sum to 100.
4. Rate each alternative against each criterion from 1 to 10.
5. Identify potential risks for every alternative.
6. Call score_options with your criteria and ratings.
7. Call analyze_risks with your risk assessment.
8. Use the actual returned tool results in your recommendation.

Both tools MUST be called before your final answer.

Do not invent user information.
Clearly mention assumptions and uncertainties.
Do not treat the highest score as an automatic guarantee.

FORMAT:

## Decision Overview
## Comparison of Alternatives
## Weighted Scores
## Risk Analysis
## Recommended Choice
## Why This Choice?
## Action Plan
"""

    contents = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=prompt)]
        )
    ]

    executed_tools = set()
    tool_results = []

    for _ in range(6):

        response = client.models.generate_content(
            model=MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                tools=[
                    types.Tool(
                        function_declarations=tool_declarations
                    )
                ],
                temperature=0.2
            )
        )

        candidate = response.candidates[0]
        contents.append(candidate.content)

        calls = [
            part.function_call
            for part in candidate.content.parts
            if part.function_call
        ]

        if not calls:

            if not {"score_options", "analyze_risks"}.issubset(executed_tools):
                raise RuntimeError(
                    "Agent did not execute both required tools."
                )

            return response.text, tool_results

        function_responses = []

        for call in calls:

            if call.name in executed_tools:
                continue

            args = dict(call.args)

            result = execute_tool(call.name, args)

            executed_tools.add(call.name)

            tool_results.append({
                "tool": call.name,
                "result": result
            })

            function_responses.append(
                types.Part.from_function_response(
                    name=call.name,
                    response={"result": result},
                    id=call.id
                )
            )

        if not function_responses:
            raise RuntimeError(
                "Agent requested no new tool executions."
            )

        contents.append(
            types.Content(
                role="user",
                parts=function_responses
            )
        )

    raise RuntimeError("Agent exceeded its execution limit.")


# ---------------- USER INTERFACE ----------------

st.divider()

st.header("Let's make a decision")

decision = st.text_area(
    "What decision are you trying to make?",
    placeholder="Example: Should I accept an internship or prepare for placements?",
    height=100
)

options = st.text_input(
    "Available alternatives (comma separated)",
    placeholder="Internship, Placement Preparation, Higher Studies"
)

priorities = st.text_area(
    "What matters most to you?",
    placeholder="Career growth, salary, learning, work-life balance..."
)

constraints = st.text_area(
    "What are your limitations?",
    placeholder="Budget, time, location, academic commitments..."
)

analyze = st.button(
    "🚀 Analyze My Decision",
    type="primary",
    use_container_width=True
)


# ---------------- RESULTS ----------------

if analyze:

    option_list = [
        item.strip()
        for item in options.split(",")
        if item.strip()
    ]

    if not decision.strip() or not priorities.strip():

        st.warning("Please enter your decision and priorities.")

    elif len(option_list) < 2:

        st.warning("Please provide at least two alternatives.")

    elif len(option_list) > 5:

        st.warning("Please provide no more than five alternatives.")

    elif len(set(option_list)) != len(option_list):

        st.warning("Please provide unique alternatives.")

    else:

        try:

            with st.spinner(
                "DecisionMate is thinking and executing its tools..."
            ):

                answer, tool_results = run_agent(
                    decision,
                    option_list,
                    priorities,
                    constraints or "No constraints specified."
                )

            st.success("Decision analysis completed!")

            st.markdown(answer)

            st.divider()

            st.subheader("⚙️ Agent Execution Details")

            for item in tool_results:

                with st.expander(item["tool"]):
                    st.json(item["result"])

        except Exception as error:

            st.error("Decision analysis failed.")

            st.code(str(error))
