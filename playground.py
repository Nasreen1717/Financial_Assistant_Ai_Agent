import openai
from phi.agent import Agent
import phi.api
from phi.model.openai import OpenAIChat
from phi.tools.yfinance import YFinanceTools
from phi.tools.duckduckgo import DuckDuckGo
from dotenv import load_dotenv
from phi.model.groq import Groq

import os
import phi
from phi.playground import Playground, serve_playground_app

# Load environment variables from .env file
load_dotenv()

# Set phi.api with the correct API key (e.g., GROQ_API_KEY from .env)
phi.api = os.getenv("GROQ_API_KEY")  # Adjust key name based on your .env file

# Web search agent
web_search_agent = Agent(
    name="Web Search Agent",
    role="Search the web for the information",
    model=Groq(id="llama-3.3-70b-versatile"),
    tools=[DuckDuckGo()],
    instructions=["Always include sources", "Respond only with web-based info if relevant", 
                  "If asked about skills, mention I can search the web for information and cite sources"],
    show_tool_calls=True,
    markdown=True,
)

## Financial agent
finance_agent = Agent(
    name="Finance AI Agent",
    model=Groq(id="llama-3.3-70b-versatile"),
    tools=[
        YFinanceTools(stock_price=True, analyst_recommendations=True, stock_fundamentals=True,
                      company_news=True),
    ],
    instructions=["Use tables to display the data", "Respond only with financial data if relevant", 
                  "If asked about skills, mention I can provide financial data like stock prices and news in tables"],
    show_tool_calls=True,
    markdown=True,
)

# Create the app with agents (removed unsupported default_instructions)
app = Playground(agents=[finance_agent, web_search_agent]).get_app()

if __name__ == "__main__":
    serve_playground_app("playground:app", reload=True)