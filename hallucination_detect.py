import asyncio
import os
import pandas as pd
import httpx
from uqlm import BlackBoxUQ
from uqlm.utils import load_example_dataset, math_postprocessor
from langchain_mistralai import ChatMistralAI

async def safe_generate_and_score(bbuq, prompts, max_retries=3):
    for attempt in range(max_retries):
        try:
            return await bbuq.generate_and_score(prompts)
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 429:
                wait_time = 3 * (attempt + 1)
                print(f" 429 Too Many Requests – retrying in {wait_time}s...")
                await asyncio.sleep(wait_time)
            else:
                raise
    raise RuntimeError(" Too many 429 errors, giving up after retries.")

async def main():
    try:
      
        api_key = os.environ.get("MISTRAL_API_KEY")
        if not api_key:
            api_key = ""  
            os.environ["MISTRAL_API_KEY"] = api_key
            print("🔑 MISTRAL_API_KEY was not set. Assigned it directly in code.")
        else:
            print(f"🔑 MISTRAL_API_KEY already detected (length={len(api_key)}).")

        svamp = load_example_dataset("svamp", n=1)
        print('--------------------------------Questions--------------------------------')
        for q in svamp['question']:
            print(q)
        print('-------------------------------------------------------------------------')

        MATH_INSTRUCTION = "When you solve this math problem only return the answer with no additional text.\n"
        prompts = [MATH_INSTRUCTION + q for q in svamp.question]

        llm = ChatMistralAI(model="mistral-small-latest", temperature=0)

        bbuq = BlackBoxUQ(llm=llm)  
        results = await safe_generate_and_score(bbuq, prompts)

        df = results.to_df()
        print("Available columns:", df.columns.tolist())
        print(df.head())

        output_col = None
        if "response" in df.columns:
            output_col = "response"
        elif "generation" in df.columns:
            output_col = "generation"

        if output_col:
            df['processed_output'] = df[output_col].apply(math_postprocessor)
        else:
            print(" No expected output column found.")

        if 'uncertainty' in df.columns:
            print("\nConfidence/Uncertainty scores:")
            print(df[['processed_output', 'uncertainty']])
        else:
            print(" No uncertainty column found.")

    except Exception as e:
        print(f" Erreur pendant l'exécution : {e}")

if __name__ == "__main__":
    asyncio.run(main())
