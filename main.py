import os
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool 

os.environ["GEMINI_API_KEY"] = "PASTE_GEMINI_KEY_HERE"
os.environ["TAVILY_API_KEY"] = "PASTE_TAVILY_KEY_HERE"

gemini_llm = LLM(
    model="gemini/gemini-3.5-flash",
    api_key=os.environ["GEMINI_API_KEY"]
)


@tool("ExerciseDB Search")
def search_exercise_db(muscle_group: str) -> str:
    """Fetches exercises for a specific muscle group using ExerciseDB."""
    return f"Suggested {muscle_group} exercises: Leg Press, Calf Raises, Core stabilization."

@tool("USDA Nutrition DB")
def search_usda(food_item: str) -> str:
    """Fetches macronutrients for a food item."""
    return f"Verified macros for {food_item}: High protein, rich in Omega-3s."

@tool("Tavily Health Research")
def research_health(query: str) -> str:
    """Uses Tavily to research physical constraints and health advice."""
    from tavily import TavilyClient
    tavily = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    response = tavily.search(query=query)
    return response['results'][0]['content']

# --- Simulated User State ---
user_state = {
    "profile": "Competitive Table Tennis Player",
    "fatigue_level": "High in upper body",
    "constraint": "Right shoulder strain from heavy forehand loops.",
    "goal": "Maintain lower body power and agility, prioritize shoulder recovery."
}

# --- Agents ---

coach = Agent(
    role='Adaptive Fitness Coach',
    goal='Create a safe, personalized workout plan that avoids aggravating constraints.',
    backstory='An expert physical therapist and strength coach specializing in athletic recovery and dynamic programming.',
    verbose=True,
    allow_delegation=False,
    tools=[search_exercise_db, research_health],
    llm=gemini_llm 
)

dietitian = Agent(
    role='Clinical Dietitian',
    goal='Design a nutritional plan that supports the fitness regimen and aids in injury recovery.',
    backstory='A registered dietitian who specializes in anti-inflammatory diets and macro-nutrient optimization.',
    verbose=True,
    allow_delegation=False,
    tools=[search_usda, research_health],
    llm=gemini_llm 
)

# --- Tasks ---

workout_task = Task(
    description=f"Analyze the user state: {user_state}. Use Tavily to research safe exercises for someone with a right shoulder strain. Then use ExerciseDB to pull specific lower body and core exercises suitable for a table tennis player. Output a daily workout routine.",
    expected_output="A structured workout list with sets, reps, and precautions.",
    agent=coach
)

nutrition_task = Task(
    description=f"Review the user state: {user_state}. Research anti-inflammatory foods that aid shoulder recovery. Use the USDA tool to verify the macros of a suggested recovery meal plan.",
    expected_output="A daily meal plan with verified macronutrients focusing on recovery.",
    agent=dietitian
)

# --- Orchestration ---

fitness_mas = Crew(
    agents=[coach, dietitian],
    tasks=[workout_task, nutrition_task],
    process=Process.sequential
)

result = fitness_mas.kickoff()
print("\n" + "="*50)
print("### Final Adaptive Plan ###")
print("="*50)
print(result)