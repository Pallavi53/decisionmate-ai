import streamlit as st
import json
from google import genai
from google.genai import types

# ---------------- CONFIGURATION ----------------

st.set_page_config(
    page_title="DecisionMate AI",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 DecisionMate AI")
st.subheader("Your intelligent decision-making companion")

st.markdown(
    "Make complex decisions with AI-powered reasoning, "
    "comparative analysis and actionable recommendations."
)

# ---------------- AI CLIENT ----------------

api_key = st.secrets.get("GEMINI_API_KEY", "")

if not api_key:
    st.error("Gemini API key is not configured.")
    st.stop()

client = genai.Client(api_key=api_key)

MODEL = "gemini-3.5-flash-lite"


# ---------------- TOOL 1: DECISION SCORING ----------------

def score_options(options, criteria, ratings):
    """
    Calculates weighted scores for each alternative.
    Ratings are provided by the AI agent.
    """

    results = {}

    total_weight = sum(c["weight"] for c in criteria)

    if total_weight <= 0:
        return {"error": "Invalid criteria weights."}

    for option in options:
        weighted_score = 0

        for criterion in criteria:
            name = criterion["name"]
            weight = criterion["weight"]

            rating = ratings.get(option, {}).get(name, 5)

            rating = max(1, min(10, float(rating)))

            weighted_score += rating * weight

        results[option] = round(
            weighted_score / total_weight, 2
        )

    return results


# ---------------- TOOL 2: RISK ANALYSIS ----------------

def analyze_risks(risks):
    """
    Categorizes risks according to their severity.
    """

    result = []

    for risk in risks:
        severity = risk.get("severity", "Medium")

        if severity not in ["Low", "Medium", "High"]:
            severity = "Medium"

        result.append({
            "alternative": risk.get("alternative", "Unknown"),
            "risk": risk.get("risk", "Unspecified risk"),
            "severity": severity
        })

    return result


# ---------------- TOOL DEFINITIONS ----------------

tools = [
    types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="score_options",
                description=(
                    "Calculate weighted scores for decision alternatives "
                    "using criteria weights and AI-generated ratings. "
                    "Ratings must be between 1 and 10."
                ),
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
                            "description": (
                                "Mapping of alternative names to "
                                "criterion ratings from 1 to 10."
                            )
                        }
                    },
                    "required": ["options", "criteria", "ratings"]
                }
            ),

            types.FunctionDeclaration(
                name="analyze_risks",
                description=(
                    "Analyze and categorize potential risks "
                    "associated with each decision alternative."
                ),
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
                                    "severity": {"type": "STRING"}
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
    )
]


# ---------------- AGENT EXECUTION ----------------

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

    YOUR RESPONSIBILITIES:

    1. Understand the decision.
    2. Evaluate all alternatives.
    3. Identify important decision criteria.
    4. Assign weights to criteria based on user priorities.
       Weights must be positive and sum to 100.
    5. Rate each alternative from 1 to 10 against each criterion.
    6. Identify risks associated with each alternative.
    7. Invoke score_options to calculate weighted scores.
    8. Invoke analyze_risks to categorize risks.
    9. Use the actual tool results to produce your recommendation.

    You MUST invoke both tools before generating the final response.

    Do not invent user information.
    Clearly mention assumptions and uncertainties.
    A high score does not automatically guarantee the best decision.

    FINAL RESPONSE FORMAT:

    ## Decision Overview
    ## Comparison of Alternatives
    ## Weighted Scores
    ## Risk Analysis
    ## Recommended Choice
    ## Why This Choice?
    ## Action Plan

    Be practical, unbiased and transparent.
    """

    contents = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=prompt)]
        )
    ]

    tool_results = []

    for attempt in range(5):

        response = client.models.generate_content(
            model=MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                tools=tools,
                temperature=0.3
            )
        )

        candidate = response.candidates[0]
        contents.append(candidate.content)

        function_calls = [
            part.function_call
            for part in candidate.content.parts
            if part.function_call
        ]

        if not function_calls:
            return response.text, tool_results

        function_responses = []

        for call in function_calls:

            args = dict(call.args)

            if call.name == "score_options":
                result = score_options(**args)

            elif call.name == "analyze_risks":
                result = analyze_risks(**args)

            else:
                result = {"error": "Unknown tool"}

            tool_results.append({
                "tool": call.name,
                "result": result
            })

            function_responses.append(
                types.Part.from_function_response(
                    name=call.name,
                    response={"result": result}
                )
            )

        contents.append(
            types.Content(
                role="tool",
                parts=function_responses
            )
        )

    raise RuntimeError(
        "Agent reached its maximum tool execution limit."
    )


# ---------------- USER INTERFACE ----------------

st.divider()

st.header("Let's make a decision")

decision = st.text_area(
    "What decision are you trying to make?",
    placeholder="Example: I have two internship offers and one research opportunity. Which should I choose?",
    height=120
)

options = st.text_input(
    "Available alternatives (separate using commas)",
    placeholder="Internship A, Internship B, Research Opportunity"
)

priorities = st.text_area(
    "What matters most to you?",
    placeholder="Learning, career growth, salary, work-life balance..."
)

constraints = st.text_area(
    "Any limitations or constraints?",
    placeholder="Budget, location, time, eligibility, deadlines..."
)

analyze = st.button(
    "🚀 Analyze My Decision",
    type="primary",
    use_container_width=True
)


# ---------------- RESULTS ----------------

if analyze:

    if not decision.strip() or not options.strip() or not priorities.strip():
        st.warning(
            "Please provide your decision, alternatives and priorities."
        )

    else:

        option_list = [
            item.strip()
            for item in options.split(",")
            if item.strip()
        ]

        if len(option_list) < 2:
            st.warning("Please provide at least two alternatives.")

        elif len(option_list) > 5:
            st.warning("Please limit your alternatives to five.")

        elif len(set(option_list)) != len(option_list):
            st.warning("Please enter unique alternative names.")

        else:

            try:
                with st.spinner(
                    "DecisionMate is evaluating your alternatives..."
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

            except Exception as e:
                st.error(
                    "Unable to complete the analysis. "
                    "Please check your API configuration and try again."
                )
                st.caption(str(e))
