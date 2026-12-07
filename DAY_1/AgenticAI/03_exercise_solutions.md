# Solutions: Build your first agent

> ⚠️ Try each task yourself first. You learn more from 10 minutes of being stuck than from reading this.

---

## Task 1: Give the agent a new tool

```python
FAKE_WEATHER = {"london": "9°C, heavy rain", "paris": "12°C, cloudy", "tokyo": "15°C, clear skies",
                "lahore": "24°C, sunny", "new york": "3°C, snow"}

def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    weather = FAKE_WEATHER.get(city.strip().lower())
    if weather:
        return f"{city}: {weather}"
    return f"No weather data for '{city}'. Known cities: {', '.join(c.title() for c in FAKE_WEATHER)}."

TOOLS["get_weather"] = get_weather
TOOL_SCHEMAS.append(tool_schema(
    "get_weather",
    "Get the current weather for a city. Use it whenever the user asks about weather, rain, umbrellas, or what to wear.",
    {"city": {"type": "string", "description": "City name, e.g. 'London'"}},
    ["city"],
))

print(run_agent("Should I take an umbrella in London or in Paris today? Check both."))
print(run_agent("What's the weather in Berlin?"))
```

**What you should notice**

- The loop (`run_agent`) didn't change at all. **New capability = function + schema.**
- For "London or Paris", the model usually makes **two calls**, often both in the _same step_ (parallel tool calls).
- For Berlin, the tool returns a helpful "not found" message and the model passes it on honestly. **Good tool outputs make good agents.** A tool that returns `None` or crashes gives the model nothing to work with.
- If running Task 1 twice gives you duplicate tools: re-run the Step 3 cell to reset `TOOL_SCHEMAS`.

---

## Task 2: Break it on purpose (`max_steps=1`)

**What happens:** the model uses its single step to call `get_current_datetime`, and then the loop ends. You get `⚠️ Stopped: reached max_steps before finishing.` and never an answer.

**Minimum that works:** usually **3**. Step 1 gets the date, step 2 calls the calculator, step 3 writes the final answer (a step with no tool call). Sometimes 2, if the model calls both tools in parallel.

**Lesson:** the **final answer is a step too**. Set `max_steps` comfortably above what a task needs (8–15 is typical for simple agents), but never unlimited, because a confused agent can loop forever and burn money.

---

## Task 3: Error recovery

**What happens:** step 1's calculator call returns `ERROR: ConnectionError: calculator service timed out, please retry`. The model **reads that like any other observation** and simply calls the calculator again in the next step, which succeeds.

**If `run_tool()` didn't catch exceptions:** the Python exception would crash `run_agent` and the whole task would die over one temporary hiccup. By turning errors into text, you let the **model** decide how to handle them (retry, try a different tool, or tell the user).

**Bonus observation:** you may also have seen `⚠️ LLM call failed (400: Tool call validation failed...)`. That's the _model itself_ producing a malformed tool call, and `call_llm` retried. So agents need error handling in **two places**: around tools (`run_tool`) _and_ around the LLM call (`call_llm`).

---

## Task 4: Human-in-the-loop approval

```python
def add_todo_with_approval(task: str) -> str:
    """Add a task to the user's to-do list file (asks the user for approval first)."""
    answer = input(f"🤖 Agent wants to add '{task}' to your to-do list. Approve? (y/n) ")
    if answer.strip().lower() in ("y", "yes"):
        return add_todo(task)
    return f"The user REJECTED adding '{task}'. Do not retry this; tell the user it was not added."

TOOLS["add_todo"] = add_todo_with_approval

print(run_agent("Add 'watch the Andrew Ng agents video' and 'read Anthropic's agents article' to my to-do list."))

TOOLS["add_todo"] = add_todo   # restore when you're done
```

**What you should notice**

- We didn't touch the schema. The model doesn't even know approval exists. **Guardrails live in your code, not in the prompt.** (A prompt like "please ask before adding" can be ignored; code can't.)
- When you answer `n`, the rejection message goes back as the tool result, and the model reports it honestly instead of claiming success.
- This is exactly how coding agents ask "Allow this command?" before running something risky.

---

## Bonus: Automatic function calling (Gemini)

**What the SDK did for you:**

- Built the tool schemas **from your type hints and docstrings** (that's why the docstrings have an `Args:` section).
- Ran the **whole loop**: call model → execute functions → send results back → repeat → final answer.
- Recorded every step in the chat history.

**What you lost compared to `run_agent()`:**

- **Visibility while running:** no live Thought/Action/Observation printing (you only inspect afterwards).
- **Control:** no easy place for your own `max_steps` logic, custom error messages, or **approval before an action**. That's why the bonus deliberately didn't give it `add_todo`.
- **Portability:** this code only works with Gemini. Your `run_agent()` works with any OpenAI-compatible provider.

**The big lesson:** frameworks are convenient, but they're **the same loop you wrote**. Now that you've built it once, LangGraph, the OpenAI Agents SDK, Google ADK, and the Claude Agent SDK will feel familiar: they all add tracing, memory, retries, multi-agent support, and approvals around this core.
