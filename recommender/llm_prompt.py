import os
from typing import List, Tuple
from .config import OPENAI_API_KEY_ENV, LLM_PROVIDER


# A small, reusable few-shot prompt template for recommendations
FEW_SHOT_EXAMPLES = [
    {
        'pref': 'I like high fantasy with epic quests and rich worldbuilding',
        'rec': ['The Lord of the Rings', 'The Hobbit', 'The Silmarillion']
    },
    {
        'pref': 'detective stories with clever mysteries and a female lead',
        'rec': ['Gone Girl', 'The Girl with the Dragon Tattoo']
    }
]


def build_prompt(user_pref: str, candidates: List[Tuple[int, str]]):
    """Build a prompt that gives the LLM the user preference, a few-shot list of examples,
    and the candidate books (title + short metadata). The LLM should return a ranked list of
    candidate ids in order of preference."""
    s = 'You are a book recommender.\n'
    s += 'The user preference: "' + user_pref + '"\n'
    s += '\nExamples:\n'
    for ex in FEW_SHOT_EXAMPLES:
        s += f"Preference: {ex['pref']}\nRecommended: {', '.join(ex['rec'])}\n\n"
    s += '\nCandidates:\n'
    for bid, title in candidates:
        s += f"{bid}: {title}\n"
    s += '\nTask: Return the candidate ids ordered by best match to the preference, highest first, as a comma-separated list.'
    return s


# Simple OpenAI wrapper (you can swap to other LLMs/providers)


def call_openai(prompt: str, api_key: str | None = None, max_tokens: int = 128):
    try:
        import openai
    except Exception as e:
        raise RuntimeError('install openai to use LLM re-ranker') from e
    api_key = api_key or os.environ.get(OPENAI_API_KEY_ENV)
    if not api_key:
        raise RuntimeError('OPENAI_API_KEY not set')
    openai.api_key = api_key
    resp = openai.ChatCompletion.create(
        model='gpt-3.5-turbo',
        messages=[{'role': 'system', 'content': 'You are a helpful book recommender.'},
                  {'role': 'user', 'content': prompt}],
        max_tokens=max_tokens,
        temperature=0.2,
    )
    return resp['choices'][0]['message']['content'].strip()


def llm_rerank(user_pref: str, candidates: List[Tuple[int, str]]):
    prompt = build_prompt(user_pref, candidates)
    if LLM_PROVIDER == 'openai':
        out = call_openai(prompt)
        # parser: expect something like "12,5,8"
        out = out.replace(' ', '')
        parts = [p for p in out.split(',') if p.isdigit()]
        return [int(p) for p in parts if p in {str(bid) for bid, _ in candidates}]
    else:
        # fallback: score by simple keyword overlap
        return [bid for _, bid in scored]
