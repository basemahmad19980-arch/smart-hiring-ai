from search import search

from openai import OpenAI
import os
import dotenv

dotenv.load_dotenv()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

# =========================
# LLM Client (DeepSeek official API, or OpenRouter fallback)
# =========================

if DEEPSEEK_API_KEY:

    MODEL = os.getenv("MODEL", "deepseek-flash")

    client = OpenAI(
        base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
        api_key=DEEPSEEK_API_KEY,
        timeout=120.0,
        max_retries=2,
    )

else:

    MODEL = os.getenv("MODEL", "google/gemma-4-26b-a4b-it:free")

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        timeout=120.0,
        max_retries=2,
    )



# =========================
# Final Answer LLM
# =========================

ANSWER_PROMPT = """

You are an AI recruitment assistant.

Answer the question using ONLY the provided context.

Rules:

- Do not invent information.
- If information is missing, say:
  "I could not find enough information."
- Mention candidate names.
- Explain why they match.
- Keep the answer concise.

Question:

{question}


Context:

{context}

"""



def generate_answer(question, results):


    context = ""


    for r in results:

        context += f"""

Candidate file:
{r['file']}

Section:
{r['section']}

Information:
{r['text']}

--------------------

"""


    prompt = ANSWER_PROMPT.format(

        question=question,

        context=context

    )


    try:

        response = client.chat.completions.create(

            model=MODEL,

            messages=[

                {
                    "role": "user",
                    "content": prompt
                }

            ]

        )

        return response.choices[0].message.content

    except Exception as e:

        return f"Could not generate an answer: {e}"




# =========================
# Application
# =========================

if __name__ == "__main__":


    print(
        "CV Search Assistant"
    )


    while True:


        question = input(
            "\nAsk a question (or exit): "
        )


        if question.lower() == "exit":
            break



        results = search(
            question,
            k=5
        )


        answer = generate_answer(
            question,
            results
        )


        print("\n====================")
        print(answer)
        print("====================")

