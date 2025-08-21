# llm_reranker.py

from typing import List, Dict
import openai

class LLMReRanker:
    def __init__(self,
                 api_key: str,
                 model: str = "gpt-4.1-mini",
                 temperature: float = 0.7):
        """
        api_key: your OpenAI key
        model: LLM to use
        temperature: 0.0 for deterministic scoring
        """
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.temperature = temperature

    def build_prompt(self,
                     user_context: str,
                     candidates: List[str]
                     ) -> str:
        """
        Constructs a few-shot prompt to rate each candidate 1–5
        based on the user's most recent purchase context.
        """
        prompt = (
            "You are a savvy product recommender. "
            "A user just bought the item described below. "
            "Rate how well each of the following products matches their taste, "
            "on a scale from 1 (poor match) to 5 (excellent match).\n\n"
            f"User recently bought: {user_context}\n\n"
            "Products to rate:\n"
        )
        for i, desc in enumerate(candidates, start=1):
            prompt += f"{i}) {desc}\n"
        prompt += (
            "\n"
            "Respond **only** in the format “1:4;2:2;3:5;…”, with no extra text.\n\n"
            "### Example\n"
            "User recently bought: A structured blue cotton shirt with subtle white stripes.\n"
            "Products:\n"
            "1) A navy cotton shirt with thin white stripes.\n"
            "2) A bright red silk blouse with floral print.\n"
            "3) A white linen shirt with blue checks.\n"
            "Output: 1:5;2:1;3:3\n\n"
            "Now rate the real candidates above."
        )
        return prompt

    def call_llm(self, prompt: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role":"user", "content": prompt}],
            temperature=self.temperature
        )
        return resp.choices[0].message.content.strip()

    def parse_scores(self, raw: str) -> Dict[int, int]:
        """
        Parses “1:4;2:2;3:5” into {1:4, 2:2, 3:5}.
        """
        scores = {}
        for part in raw.split(";"):
            if not part.strip(): continue
            idx, score = part.split(":")
            scores[int(idx)] = int(score)
        return scores

    def rerank(self,
               candidate_ids: List[int],
               scores: Dict[int, int]
               ) -> List[int]:
        """
        Returns candidate_ids sorted by the LLM score descending.
        """
        return [
            candidate_ids[i - 1]
            for i, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)
        ]
