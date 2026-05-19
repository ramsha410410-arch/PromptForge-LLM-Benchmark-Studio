# app.py
import streamlit as tf
import os
import time
import tiktoken
from dotenv import load_dotenv
from google import genai
from google.genai import types
import plotly.graph_objects as go

# Load environments
load_dotenv()

# Page config
tf.set_page_config(layout="wide", page_title="PromptForge - Free Multi-LLM Studio")

# --- EMBEDDED BENCHMARK DATA (No external file needed!) ---
BENCHMARK_DATASET = {
    "Creative Writing": [
        "Write a poem about a lonely satellite orbiting Mars.",
        "Draft a sci-fi micro-story (under 150 words) about time travel going wrong."
    ],
    "Code Generation": [
        "Write a Python function to check if a binary tree is balanced.",
        "Create a SQL query to find the second highest salary from an Employee table."
    ],
    "Summarization": [
        "Summarize the concept of Quantum Entanglement in two sentences for a 10-year-old.",
        "Provide a 3-bullet-point summary of the history of the internet."
    ],
    "Classification": [
        "Classify the sentiment (Positive, Negative, Neutral) of: 'The food was okay, but the service took forever.'"
    ],
    "Structured Extraction": [
        "Extract named entities (People, Places, Dates) from: 'Elon Musk visited Berlin in October 2023.'"
    ]
}

FEW_SHOT_EXAMPLES = {
    "Creative Writing": "\nExample 1:\nPrompt: Write a micro-story about a robot.\nOutput: Unit 44 felt the rain. It wasn't programmed to feel, yet the water short-circuited something deep inside, causing a spark that felt suspiciously like a tear.\n",
    "Code Generation": "\nExample 1:\nPrompt: Write a Python function to add two numbers.\nOutput:\ndef add(a, b):\n    return a + b\n",
    "Summarization": "\nExample 1:\nPrompt: Summarize water cycle.\nOutput: Water evaporates from Earth, condenses into clouds, and falls back as rain or snow in a continuous cycle.\n",
    "Classification": "\nExample 1:\nPrompt: Classify: 'I hate waiting.'\nOutput: Negative\n",
    "Structured Extraction": "\nExample 1:\nPrompt: Extract from: 'John bought an iPhone for $999.'\nOutput: {\"item\": \"iPhone\", \"price\": \"999\", \"currency\": \"USD\"}\n"
}

COT_PROMPT = "\nThink step-by-step before arriving at your final answer. Outline your reasoning clearly."
REACT_PROMPT = "\nUse the ReAct framework (Thought -> Action -> Observation) to solve this."

STRUCTURED_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "extracted_entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "value": {"type": "string"}
                },
                "required": ["key", "value"]
            }
        }
    },
    "required": ["extracted_entities"]
}

# Initialize API client
gemini_client = None
if os.getenv("GEMINI_API_KEY"):
    gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

PRICING = {
    "gemini-1.5-flash": {"input": 0.075 / 1e6, "output": 0.30 / 1e6},
    "gemini-1.5-pro": {"input": 1.25 / 1e6, "output": 5.00 / 1e6}
}

if "ledger" not in tf.session_state:
    tf.session_state.ledger = []

def count_tokens(text):
    try:
        encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))
    except:
        return len(text.split())

def build_prompt(query, category, strategy):
    system_prompt = "You are an advanced generative AI assistant benchmarking studio endpoint."
    user_prompt = query
    if strategy == "Few-Shot":
        user_prompt = FEW_SHOT_EXAMPLES.get(category, "") + f"\nNow do this:\nPrompt: {query}\nOutput:"
    elif strategy == "Chain-of-Thought (CoT)":
        user_prompt = query + COT_PROMPT
    elif strategy == "ReAct":
        user_prompt = query + REACT_PROMPT
    return system_prompt, user_prompt

def call_gemini(model, system_prompt, user_prompt, temp, structured=False, stream_placeholder=None):
    if not gemini_client:
        return "Gemini API Key missing in .env file! Please check your configuration.", 0, 0, 0
    t0 = time.time()
    try:
        config_args = {"temperature": temp, "system_instruction": system_prompt}
        if structured:
            config_args["response_mime_type"] = "application/json"
            config_args["response_schema"] = STRUCTURED_JSON_SCHEMA
        config = types.GenerateContentConfig(**config_args)
        
        if stream_placeholder and not structured:
            response_stream = gemini_client.models.generate_content_stream(model=model, contents=user_prompt, config=config)
            full_text = ""
            for chunk in response_stream:
                if chunk.text:
                    full_text += chunk.text
                    stream_placeholder.markdown(full_text + "▌")
            stream_placeholder.markdown(full_text)
            return full_text, count_tokens(system_prompt+user_prompt), count_tokens(full_text), (time.time()-t0)*1000
        else:
            res = gemini_client.models.generate_content(model=model, contents=user_prompt, config=config)
            if stream_placeholder:
                stream_placeholder.markdown(res.text)
            return res.text, count_tokens(system_prompt+user_prompt), count_tokens(res.text), (time.time()-t0)*1000
    except Exception as e:
        return f"Error: {str(e)}", 0, 0, 0

# --- Streamlit UI Render ---
tf.title("⚙️ PromptForge — Multi-LLM Studio")
tf.markdown("If you see this, the app is working perfectly!")

tf.sidebar.header("🛠️ Benchmarking Setup")
category = tf.sidebar.selectbox("1. Target Task Category", list(BENCHMARK_DATASET.keys()))
queries = BENCHMARK_DATASET[category]
selected_query = tf.sidebar.selectbox("2. Select Benchmark Prompt", queries)
strategy = tf.sidebar.selectbox("3. Prompting Strategy", ["Zero-Shot", "Few-Shot", "Chain-of-Thought (CoT)", "ReAct"])
temperature = tf.sidebar.slider("4. Temperature Tuning", 0.0, 1.5, 0.7, 0.1)
streaming_enabled = tf.sidebar.checkbox("Enable Live Streaming Responses", value=True)

model_a = "gemini-1.5-flash"
model_b = "gemini-1.5-pro"

sys_p, usr_p = build_prompt(selected_query, category, strategy)

tf.subheader("🔍 Aggregated Evaluative Prompt Preview")
with tf.expander("Show engineered context inputs"):
    tf.text_area("System Prompt", sys_p, height=70, disabled=True)
    tf.text_area("User Prompt", usr_p, height=100, disabled=True)

if tf.button("🔥 Run Side-By-Side Arena Evaluation", use_container_width=True):
    is_structured = (category == "Structured Extraction")
    col1, col2 = tf.columns(2)
    with col1:
        tf.subheader(f"🤖 {model_a}")
        stream_p1 = tf.empty() if streaming_enabled else None
        output_a, in_a, out_a, lat_a = call_gemini(model_a, sys_p, usr_p, temperature, is_structured, stream_p1)
        cost_a = (in_a * PRICING[model_a]["input"]) + (out_a * PRICING[model_a]["output"])
    with col2:
        tf.subheader(f"🤖 {model_b}")
        stream_p2 = tf.empty() if streaming_enabled else None
        output_b, in_b, out_b, lat_b = call_gemini(model_b, sys_p, usr_p, temperature, is_structured, stream_p2)
        cost_b = (in_b * PRICING[model_b]["input"]) + (out_b * PRICING[model_b]["output"])
        
    run_entry = {
        "timestamp": time.strftime("%H:%M:%S"), "task": category, "strategy": strategy,
        "model_a": model_a, "lat_a": lat_a, "tokens_a": in_a + out_a, "cost_a": cost_a,
        "model_b": model_b, "lat_b": lat_b, "tokens_b": in_b + out_b, "cost_b": cost_b
    }
    tf.session_state.ledger.append(run_entry)

if tf.session_state.ledger:
    tf.write("---")
    tf.header("📊 Real-Time Performance Analytics Ledger")
    latest = tf.session_state.ledger[-1]
    fig = go.Figure()
    fig.add_trace(go.Bar(name=latest["model_a"], x=["Latency (ms)", "Total Tokens"], y=[latest["lat_a"], latest["tokens_a"]]))
    fig.add_trace(go.Bar(name=latest["model_b"], x=["Latency (ms)", "Total Tokens"], y=[latest["lat_b"], latest["tokens_b"]]))
    tf.plotly_chart(fig, use_container_width=True)
    tf.dataframe(tf.session_state.ledger)