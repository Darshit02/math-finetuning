FastLanguageModel.for_inference(model)
def ask_math(problem):
    prompt = PROMPT_TEMPLATE.format(problem, "")
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    
    outputs = model.generate(
        **inputs,
        max_new_tokens = 512,
        temperature    = 0.1,  
        do_sample      = True,
        pad_token_id   = tokenizer.eos_token_id,
    )
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response.split("### Solution:")[-1].strip()
test_problems = [
    "Find the derivative of f(x) = x³·ln(x)",
    "Solve the integral: ∫ x·sin(x) dx",
    "Find eigenvalues of [[3, 1], [1, 3]]",
]

for problem in test_problems:
    print(f"Problem: {problem}")
    print(f"Answer:\n{ask_math(problem)}")
    print("-" * 60)