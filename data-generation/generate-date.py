from transformers import pipeline
import json
from tqdm import tqdm

generator = pipeline(
    "text-generation",
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    device_map="auto"
)

topics = [
    "integration by parts", "eigenvalues and eigenvectors",
    "differential equations", "probability and Bayes theorem",
    "matrix operations", "Taylor and Maclaurin series",
    "limits and continuity", "vector calculus",
    "complex numbers", "linear transformations"
]

dataset = []

def generate_prompt(topic):
    return f"""
Generate 5 complex {topic} problems with step-by-step solutions.

Return ONLY valid JSON:
[
  {{"instruction": "problem", "input": "", "output": "Step 1: ... Step 2: ... Final answer: ..."}}
]
"""

for topic in tqdm(topics):
    prompt = generate_prompt(topic)

    response = generator(
        prompt,
        max_new_tokens=800,
        temperature=0.7,
        do_sample=True
    )[0]["generated_text"]

    try:
        json_start = response.find("[")
        json_end = response.rfind("]") + 1
        json_data = json.loads(response[json_start:json_end])
        dataset.extend(json_data)
    except:
        print(f"Skipping {topic} due to parse error")

with open("math_dataset.json", "w") as f:
    json.dump(dataset, f, indent=2)

print("Done", len(dataset))