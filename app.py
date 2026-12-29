import streamlit as st
import json
from google import genai
from google.genai import types

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="DecisionMate AI",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 DecisionMate AI")
st.subheader("Your Intelligent Decision-Making Companion")

st.markdown(
    """
    Make better decisions with AI-powered reasoning,
    alternative comparison, weighted scoring and risk analysis.
    """
)

# ==========================================
# GEMINI CONFIGURATION
# ==========================================

try:
    API_KEY = st.secrets["GEMINI_API_KEY"]
except Exception:
    st.error("Gemini API key is missing. Configure Streamlit Secrets.")
    st.stop()

client = genai.Client(api_key=API_KEY)

MODEL = "gemini-3.5-flash-lite"


# ==========================================
# TOOL 1: WEIGHTED DECISION SCORING
# ==========================================

def score_options(options, criteria, ratings_json):

    ratings = json.loads(ratings_json)

    total_weight = sum(
        float(c["weight"]) for c in criteria
    )

    if total_weight <= 0:
        return {"error": "Invalid criteria weights"}

    results = {}

    for option in options:

        weighted_score = 0

        for criterion in criteria:

            name = criterion["name"]
            weight = float(criterion["weight"])

            rating = float(
                ratings.get(option, {}).get(name, 5)
            )

            rating = max(1, min(10, rating))

            weighted_score += rating * weight

        results[option] = round(
            weighted_score / total_weight, 2
        )

    return results


# ==========================================
# TOOL 2: RISK ANALYSIS
# ==========================================

def analyze_risks(risks):

    results = []

    for risk in risks:

        severity = risk.get("severity", "Medium")

        if severity not in ["Low", "Medium", "High"]:
            severity = "Medium"

        results.append({
            "alternative": risk.get(
                "alternative", "Unknown"
            ),
            "risk": risk.get(
                "risk", "Unspecified risk"
            ),
            "severity": severity
        })

    return results


# ==========================================
# TOOL DECLARATIONS
# ==========================================

tool_declarations = [

    types.FunctionDeclaration(
        name="score_options",
        description=(
            "Calculate weighted scores for all decision alternatives. "
            "Use ratings from 1 to 10. Criteria weights must sum to 100."
        ),
        parameters={
            "type": "OBJECT",
            "properties": {

                "options": {
                    "type": "ARRAY",
                    "items": {
                        "type": "STRING"
                    }
                },

                "criteria": {
                    "type": "ARRAY",
                    "items": {
                        "type": "OBJECT",
                        "properties": {
                            "name": {
                                "type": "STRING"
                            },
                            "weight": {
                                "type": "NUMBER"
                            }
                        },
                        "required": [
                            "name",
                            "weight"
                        ]
                    }
                },

                "ratings_json": {
                    "type": "STRING",
                    "description": (
                        "JSON string mapping each alternative "
                        "to its ratings for every criterion."
                    )
                }
            },

            "required": [
                "options",
                "criteria",
                "ratings_json"
            ]
        }
    ),

    types.FunctionDeclaration(
        name="analyze_risks",
        description=(
            "Analyze risks associated with each alternative "
            "and classify their severity."
        ),
        parameters={
            "type": "OBJECT",
            "properties": {

                "risks_json": {
                    "type": "STRING",
                    "description": (
                        "JSON string containing a list of risks. "
                        "Each risk must contain alternative, "
                        "risk and severity."
                    )
                }
            },

            "required": [
                "risks_json"
            ]
        }
    )
]


# ==========================================
# TOOL EXECUTION
# ==========================================

def execute_tool(name, args):

    if name == "score_options":

        return score_options(
            options=args["options"],
            criteria=args["criteria"],
            ratings_json=args["ratings_json"]
        )

    elif name == "analyze_risks":

        risks = json.loads(args["risks_json"])

        return analyze_risks(risks)

    return {
        "error": "Unknown tool requested"
    }


# ==========================================
# AGENT ORCHESTRATION
# ==========================================

def run_agent(decision, options, priorities, constraints):

    prompt = f"""
You are DecisionMate, an intelligent decision-making agent.

Analyze the following decision.

DECISION:
{decision}

ALTERNATIVES:
{options}

USER PRIORITIES:
{priorities}

USER CONSTRAINTS:
{constraints}

YOUR OBJECTIVES:

1. Understand the user's decision.
2. Evaluate all alternatives.
3. Identify 3 to 5 relevant decision criteria.
4. Assign positive weights to the criteria.
5. Ensure all weights sum to exactly 100.
6. Rate every alternative against every criterion.
7. Ratings must be between 1 and 10.
8. Identify at least one potential risk per alternative.
9. Invoke the score_options tool.
10. Invoke the analyze_risks tool.
11. Use the actual results returned by both tools.

IMPORTANT:
- You MUST call both tools.
- Do not invent user information.
- Clearly identify assumptions.
- Explain uncertainty.
- Do not present scores as objective facts.
- Do not automatically recommend the highest-scoring option
  without considering the user's constraints.

FINAL RESPONSE:

## 1. Decision Overview

## 2. Alternative Comparison

## 3. Weighted Scores

## 4. Risk Analysis

## 5. Recommended Choice

## 6. Reasoning

## 7. Action Plan

Provide practical and understandable recommendations.
"""

    contents = [
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(text=prompt)
            ]
        )
    ]

    executed_tools = set()
    tool_results = []

    for attempt in range(8):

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

        if not response.candidates:
            raise RuntimeError("Gemini returned no response.")

        candidate = response.candidates[0]

        if candidate.content is None:
            raise RuntimeError("Gemini returned empty content.")

        contents.append(candidate.content)

        calls = [
            part.function_call
            for part in candidate.content.parts
            if part.function_call
        ]

        # No more function calls
        if not calls:

            required_tools = {
                "score_options",
                "analyze_risks"
            }

            if not required_tools.issubset(executed_tools):
                raise RuntimeError(
                    "Agent failed to execute all required tools."
                )

            return response.text, tool_results

        function_responses = []

        for call in calls:

            if call.name in executed_tools:
                continue

            args = dict(call.args)

            result = execute_tool(
                call.name,
                args
            )

            executed_tools.add(call.name)

            tool_results.append({
                "tool": call.name,
                "result": result
            })

            function_responses.append(
                types.Part.from_function_response(
                    name=call.name,
                    response={
                        "result": result
                    },
                    id=call.id
                )
            )

        if not function_responses:
            raise RuntimeError(
                "No new tool calls could be executed."
            )

        # Function responses are sent as user content.
        contents.append(
            types.Content(
                role="user",
                parts=function_responses
            )
        )

    raise RuntimeError(
        "Agent exceeded maximum execution attempts."
    )


# ==========================================
# USER INPUT INTERFACE
# ==========================================

st.divider()

st.header("Let's make a decision")

decision = st.text_area(
    "What decision are you trying to make?",
    placeholder=(
        "Example: Should I accept an internship "
        "or prepare for placements?"
    ),
    height=110
)

options = st.text_input(
    "Available alternatives (comma separated)",
    placeholder=(
        "Internship, Placement Preparation, Higher Studies"
    )
)

priorities = st.text_area(
    "What matters most to you?",
    placeholder=(
        "Career growth, technical skills, "
        "financial independence..."
    )
)

constraints = st.text_area(
    "What are your limitations?",
    placeholder=(
        "Budget, time, location, academic commitments..."
    )
)

analyze = st.button(
    "🚀 Analyze My Decision",
    type="primary",
    use_container_width=True
)


# ==========================================
# RESULT DISPLAY
# ==========================================

if analyze:

    option_list = [
        item.strip()
        for item in options.split(",")
        if item.strip()
    ]

    if not decision.strip():

        st.warning("Please describe your decision.")

    elif not priorities.strip():

        st.warning("Please mention your priorities.")

    elif len(option_list) < 2:

        st.warning("Please provide at least two alternatives.")

    elif len(option_list) > 5:

        st.warning("Maximum five alternatives are allowed.")

    elif len(set(option_list)) != len(option_list):

        st.warning("Alternative names must be unique.")

    else:

        try:

            with st.spinner(
                "🧠 DecisionMate is analyzing your decision..."
            ):

                answer, tool_results = run_agent(
                    decision=decision,
                    options=option_list,
                    priorities=priorities,
                    constraints=(
                        constraints
                        if constraints.strip()
                        else "No constraints specified."
                    )
                )

            st.success(
                "Your decision analysis is complete!"
            )

            st.markdown(answer)

            st.divider()

            st.subheader(
                "⚙️ Agent Execution Details"
            )

            st.caption(
                "The following tools were executed by the AI agent."
            )

            for item in tool_results:

                with st.expander(item["tool"]):

                    st.json(item["result"])

        except Exception as error:

            st.error(
                "Decision analysis could not be completed."
            )

            st.code(str(error))
