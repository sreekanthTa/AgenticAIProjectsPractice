import os
import json
import pandas as pd
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate, FewShotPromptTemplate
from langchain.chains import LLMChain
import random

# --- Load environment variables ---
load_dotenv()

# --- LLM Setup ---
llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.3-70b-versatile"
)

# --- Load enriched posts ---
if os.path.exists("./enriched_posts.json"):
    with open("enriched_posts.json") as f:
        enriched_posts_final = json.load(f)
else:
    raise FileNotFoundError("enriched_posts.json not found. Run enrichment first.")

if len(enriched_posts_final) == 0:
    raise ValueError("No enriched posts found in enriched_posts.json")

df_final = pd.DataFrame(enriched_posts_final)

def generate_post(category: str, language: str):
    # Select few-shot examples dynamically
    candidate_posts = df_final[
        (df_final["category"] == category) &
        (df_final["language"] == language)
    ]

    few_shot_examples = []
    for _, row in candidate_posts.sample(min(3, len(candidate_posts))).iterrows():
        few_shot_examples.append({
            "input": row["text"],
            "output": {
                "text": row["text"],
                "about_post": row["about_post"],
                "language": row["language"],
                "category": row["category"],
                "likes": row["likes"],
                "shares": row["shares"],
                "comments": row["comments"]
            }
        })

    if not few_shot_examples:
        print("⚠️ No existing posts found for this category/language. Generating without few-shot examples.")
        generate_template = PromptTemplate(
            input_variables=["category", "language"],
            template="""
You are a political celebrity. Write a new inspiring social media post:
- Category: {category}
- Language: {language}
- Keep the tone positive and motivating
- Add a short call to action
- Use hashtags where relevant
- Make it engaging enough to get high likes, shares, comments

Return ONLY a valid JSON with keys:
text, likes, shares, comments, about_post, language, category.
"""
        )
        generate_chain = LLMChain(llm=llm, prompt=generate_template)
        result = generate_chain.run({"category": category, "language": language})
    else:
        example_prompt = PromptTemplate(
            input_variables=["input", "output"],
            template="Post: {input}\nEnriched Output: {output}\n"
        )
        few_shot_prompt = FewShotPromptTemplate(
            examples=few_shot_examples,
            example_prompt=example_prompt,
            suffix="""
Post: {input}

You are a political celebrity. Write a new inspiring social media post:
- Follow the style and tone of above examples
- Keep the tone positive and motivating
- Add a short call to action
- Use hashtags where relevant
- Make it engaging enough to get high likes, shares, comments

Return ONLY a valid JSON with keys:
text, likes, shares, comments, about_post, language, category.
""",
            input_variables=["input"]
        )

        generate_chain = LLMChain(llm=llm, prompt=few_shot_prompt)
        result = generate_chain.run({"input": f"Category: {category}, Language: {language}"})

    # Parse JSON output
    try:
        json_result = json.loads(result)
        return json_result
    except json.JSONDecodeError:
        print("❌ Could not parse response. Raw output:")
        print(result)
        return None

# --- Example usage ---
if __name__ == "__main__":
    new_category = "Education"
    new_language = "English"
    new_post = generate_post(new_category, new_language)
    if new_post:
        print("✅ Generated Post:")
        print(json.dumps(new_post, indent=2))
