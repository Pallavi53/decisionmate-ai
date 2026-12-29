# 🧠 DecisionMate AI
### An Agentic AI-Powered Intelligent Decision-Making System

DecisionMate AI is a Generative AI-powered decision support system that helps individuals make informed decisions by evaluating alternatives based on personal priorities, constraints, weighted criteria, and potential risks.

Unlike traditional AI chatbots, DecisionMate uses an agent-based approach with Python tools to perform structured decision evaluation and generate actionable recommendations.

## 🚀 Live Demo

**[Launch DecisionMate AI](https://decisionmateai.streamlit.app/)**

## 📌 Problem Statement

People frequently face complex decisions involving multiple alternatives, competing priorities, and uncertain outcomes.

Traditional decision-making often relies on intuition without systematically comparing available choices or evaluating potential risks.

DecisionMate AI addresses this problem by combining Generative AI with structured decision-analysis tools to provide transparent, personalized, and actionable recommendations.

## 💡 Key Features

- **Decision Understanding:** Understands the user's decision and identifies available alternatives.
- **Priority Analysis:** Identifies important user preferences and constraints.
- **Weighted Scoring:** Calculates scores for alternatives using weighted decision criteria.
- **Risk Assessment:** Identifies potential risks and categorizes them by severity.
- **AI Recommendations:** Generates recommendations with detailed reasoning.
- **Action Planning:** Provides practical next steps based on the selected alternative.
- **Agent Tool Execution:** Dynamically invokes Python tools through Gemini function calling.

## 🏗️ System Architecture

```text
          USER INPUT
              |
              v
       DECISIONMATE AI
              |
              v
      Decision Understanding
              |
              v
       Identify Alternatives
              |
              v
       Extract User Priorities
              |
              v
         AI AGENT
              |
       +------+------+
       |             |
       v             v
  Scoring Tool   Risk Analysis
       |             |
       +------+------+
              |
              v
       Evaluate Results
              |
              v
      Generate Recommendation
              |
              v
         ACTION PLAN
              |
              v
         USER OUTPUT
```

## ⚙️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application logic |
| Google Gemini API | Generative AI and reasoning |
| Google GenAI SDK | Gemini API integration and function calling |
| Streamlit | Interactive web interface |
| GitHub | Version control |
| Streamlit Community Cloud | Application deployment |

## 🔄 Working Methodology

1. The user describes a decision.
2. The system identifies available alternatives.
3. Gemini analyzes priorities and constraints.
4. The AI agent identifies relevant decision criteria.
5. The agent invokes the weighted scoring tool.
6. The agent invokes the risk analysis tool.
7. Python executes the requested functions and returns results.
8. Gemini interprets the results and generates a recommendation.
9. The application displays the analysis and execution details.

## 📊 Decision Evaluation

The scoring engine uses a weighted evaluation formula:

**Weighted Score = Σ (Rating × Criterion Weight) / Total Weight**

Each alternative receives ratings between 1 and 10 against the identified criteria.

The system uses these scores as decision-support indicators rather than guaranteed outcomes.

## 📂 Project Structure

```text
decisionmate-ai/
│
├── app.py
├── requirements.txt
└── README.md
```

## 🛠️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/decisionmate-ai.git
```

### 2. Navigate to the project directory

```bash
cd decisionmate-ai
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Gemini API Key

Create a `.streamlit/secrets.toml` file:

```toml
GEMINI_API_KEY = "your_gemini_api_key"
```

Never commit your API key to GitHub.

### 5. Run the application

```bash
streamlit run app.py
```

## 🎯 Example Use Case

**Decision:** Should I pursue an internship or prepare for placements?

**Alternatives:**
- Internship
- Placement Preparation
- Higher Studies

**Priorities:**
- Career growth
- Technical skills
- Financial independence

**Constraints:**
- Limited time
- Academic commitments

DecisionMate evaluates the alternatives, calculates weighted scores, identifies risks, and generates a recommendation with an actionable plan.

## 🔮 Future Enhancements

- Interactive follow-up conversations.
- Decision history and comparison.
- Personalized decision profiles.
- Multi-agent collaboration.
- Integration with external information sources.
- Visualization of alternative scores and risk levels.

## 👩‍💻 Developer

Developed as a Generative AI and Agentic AI project exploring intelligent decision support, LLM-based reasoning, and tool-based execution.

---

**DecisionMate AI – Think Clearly. Compare Wisely. Decide Confidently.**
