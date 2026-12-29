import dotenv
from openai import OpenAI
import os


dotenv.load_dotenv()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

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

NORMALIZATION_PROMPT = """
You are an expert resume parser.

Convert the resume into JSON.

Rules:

- Never summarize.
- Never invent information.
- Keep every skill.
- Keep every experience.
- Return ONLY valid JSON.

Schema:

{
"name":"",
"summary":"",
"skills":[],
"experience":[],
"education":[],
"projects":[],
"certifications":[],
"languages":[]
}

Don't return anything else, only the json response directly.

Resume:

"""
def normalize_cv(text):

    try:

        response = client.chat.completions.create(

            model=MODEL,

            messages=[

                {
                    "role":"system",
                    "content":NORMALIZATION_PROMPT
                },

                {
                    "role":"user",
                    "content":text
                }

            ]

        )

        return response.choices[0].message.content

    except Exception as e:

        raise RuntimeError(
            f"CV normalization failed: {e}"
        ) from e