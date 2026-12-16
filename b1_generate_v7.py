"""Generates and judges the B1 v7 instruction pairs on one GPU (lab A100).

Every excerpt of the cleaned corpus gets one generation request (up to one
factual, one procedural and one comparative pair). Every pair then gets one
judge request that must quote the excerpt for each statement in the answer.
Both stages resume from their output files, so the script can be restarted
after an interruption.

Usage, from the project root:
    python b1_generate_v7.py --limit 12   # pilot on 12 seeded excerpts
    python b1_generate_v7.py              # every excerpt (resumes)

Outputs:
    outputs/b1v7_generated.jsonl: one row per excerpt, with its pairs.
    outputs/b1v7_judged.jsonl: one row per pair, with its verdict.
"""

import argparse
import hashlib
import json
import pathlib
import random
import re
import time

import torch
import transformers

CORPUS_DIR = pathlib.Path("domain_corpus")
GENERATED_PATH = pathlib.Path("outputs") / "b1v7_generated.jsonl"
JUDGED_PATH = pathlib.Path("outputs") / "b1v7_judged.jsonl"
GENERATOR_ID = "Qwen/Qwen3-30B-A3B-Instruct-2507"
CHUNK_CHARS = 6_000  # Same excerpts as the notebook's B1 section.
SEED = 44
GENERATE_TOKENS = 1024
JUDGE_TOKENS = 1024

GENERATION_PROMPT = """<source>
{source}
</source>

You write training data for an Azure Tier-1 support assistant. Using only the
source above, write up to 3 instruction-response pairs, at most one of each
type:
- factual: asks what something is, means or causes, or why a symptom occurs.
- procedural: asks how to fix, check or configure something.
- comparative: asks how two options, causes, tools or settings differ, or
  when to use which. Write it only if the source states facts about both
  sides. If you skip it, do not replace it with another type.

Instruction rules:
- Write what a real customer would type: self-contained, specific, 8 to 40
  words.
- Use exactly these forms:
{forms}
- Do not start with "I am", "I need", "How do I" or "When should I".
- Never mention the source, an article, a document or its sections, in the
  instruction or the response. Do not use its labels, such as
  "Resolution C"; say what to do instead.

Response rules:
- Each response must be a concise 1–3 sentence answer in your own words. Do
  not copy text verbatim.
- Use 40 to 80 words.
- Plain text in one paragraph: no lists, numbering, markdown, headings or
  links.
- Use only facts from the source. Copy command names, flags, setting names
  and error codes exactly; rephrase everything else.
- Do not add facts, commands or values from memory. Do not explain why
  something happens or why an option is better unless the source says so. If
  the answer is short, add another detail from the source, such as a
  prerequisite, a limit or the next check.
- If a command runs somewhere specific, such as inside the VM or in Azure
  Cloud Shell, say where, as the source does.

Return only a JSON object, with no other text:
{{"pairs": [{{"type": "factual", "instruction": "...", "response": "..."}}]}}
Return {{"pairs": []}} if the source has no troubleshooting content."""

JUDGE_PROMPT = """<source>
{source}
</source>

<pair>
{pair}
</pair>

Find the statements in the response that the source does not support. The
response was written by a model that sometimes adds reasons, benefits or
details from memory, so do not accept a statement because it sounds right.

Step 1. Split the response into its single statements: each fact, reason,
benefit, comparison and command, and where each command is run.
Step 2. For each statement, copy the shortest passage of the source that says
the same thing, word for word, in at most 25 words. Use "" if there is none.
A passage on the same topic that does not say it is not support. Write any
double quotes inside a passage as single quotes.
Step 3. Set "supported" to true only if the passage alone proves the
statement.

Example. Source: "We recommend plan B. To run the check, send `status` to the
VM with the portal's Run command." Response: "Use plan B because it is
faster. Run status in the portal."
{{"claims": [
{{"claim": "Use plan B", "quote": "We recommend plan B", "supported": true}},
{{"claim": "Plan B is faster", "quote": "", "supported": false}},
{{"claim": "status is run in the portal itself",
"quote": "send `status` to the VM", "supported": false}}],
"answers": true, "type_ok": true, "standalone": true}}

Also decide:
- answers: the response directly answers the instruction.
- type_ok: the instruction matches its type (factual: what or why;
  procedural: how to fix, check or configure; comparative: how two things
  differ or when to use which).
- standalone: the instruction and the response make sense to someone who has
  not seen the source.

Return only a JSON object like the one in the example, with no other text."""


# One form per type is assigned to each excerpt, so that the questions do not
# all share a few openings.
QUESTION_FORMS = {
    "factual": (
        'a question that starts with "Why"',
        'a question that starts with "What"',
        "the error, status or symptom first, then a question on its cause",
        'a request that starts with "Explain"',
        'a question that starts with "Is", "Does" or "Can"',
        "the name of the resource or setting first, then a question on it",
    ),
    "procedural": (
        'a question that starts with "How can we", "How should" or "How to"',
        "the symptom first, then a question on how to fix or check it",
        'a sentence that starts with "After" and says what changed, then a'
        " question on what to do",
        'a request that starts with a verb, such as "Show me" or "Help me"',
        'a question that starts with "Which" or "Where"',
        "the goal first, then a question on how to reach it",
    ),
    "comparative": (
        'a question that starts with "What is the difference between"',
        'a question that starts with "Should I" or "Should we"',
        'a request that starts with "Compare"',
        "the customer's situation first, then a question on which option fits",
        'a question that starts with "How does" or "How do" and names both'
        " options",
        'a question that starts with "Which"',
    ),
}


def question_forms(chunk_id: str) -> str:
    """Picks one question form per type for an excerpt.

    Args:
        chunk_id: The excerpt id; its hash decides the forms.

    Returns:
        One prompt line per question type.
    """
    digest = hashlib.sha256(chunk_id.encode("utf-8")).digest()
    return "\n".join(f"  - {name}: {forms[digest[index] % len(forms)]}."
                     for index, (name, forms) in enumerate(
                         QUESTION_FORMS.items()))


def split_text(text: str) -> list[str]:
    """Splits an article at paragraph breaks into excerpts.

    Args:
        text: Cleaned text from one article.

    Returns:
        Source excerpts in reading order.
    """
    parts = []
    current = ""
    for paragraph in re.split(r"\n{2,}", text):
        if current and len(current) + len(paragraph) + 2 > CHUNK_CHARS:
            parts.append(current.strip())
            current = ""
        current += paragraph + "\n\n"
    if current.strip():
        parts.append(current.strip())
    return parts


def load_excerpts() -> dict[str, dict[str, str]]:
    """Builds the excerpts with the notebook's chunk ids.

    Returns:
        Chunk id mapped to topic, source file name and text.
    """
    chunks = {}
    for path in sorted(CORPUS_DIR.glob("*.txt")):
        for index, text in enumerate(split_text(path.read_text("utf-8")), 1):
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]
            chunks[f"{path.stem}:{index:03d}:{digest}"] = {
                "topic": path.stem.split("_", 1)[0], "source": path.name,
                "text": text}
    return chunks


def parse_json(text: str) -> dict | None:
    """Parses the JSON object in a model reply.

    Args:
        text: The decoded reply, possibly wrapped in a code fence.

    Returns:
        The parsed object, or None when no valid object is found.
    """
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        value = json.loads(text[start:end + 1], strict=False)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def clean_pairs(parsed: dict | None) -> list[dict[str, str]] | None:
    """Keeps well-formed pairs from a parsed generation reply.

    Args:
        parsed: The parsed reply, or None.

    Returns:
        Pairs with string type, instruction and response; None if the
        reply had no pairs array.
    """
    if parsed is None or not isinstance(parsed.get("pairs"), list):
        return None
    keys = ("type", "instruction", "response")
    return [{key: pair[key].strip() for key in keys}
            for pair in parsed["pairs"]
            if isinstance(pair, dict)
            and all(isinstance(pair.get(key), str) for key in keys)]


def chat(model, tokenizer, prompts: list[str],
         max_new_tokens: int) -> list[str]:
    """Answers a batch of single-turn prompts with greedy decoding.

    Args:
        model: The loaded generator.
        tokenizer: Its tokenizer, padding on the left.
        prompts: User messages.
        max_new_tokens: Generation limit per reply.

    Returns:
        The decoded replies, in prompt order.
    """
    texts = [tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True,
        tokenize=False, enable_thinking=False) for prompt in prompts]
    batch = tokenizer(texts, return_tensors="pt", padding=True).to(
        model.device)
    with torch.inference_mode():
        output = model.generate(
            **batch, max_new_tokens=max_new_tokens, do_sample=False,
            temperature=None, top_p=None, top_k=None)
    return tokenizer.batch_decode(output[:, batch.input_ids.shape[1]:],
                                  skip_special_tokens=True)


def done_ids(path: pathlib.Path) -> set[str]:
    """Returns the job ids already written to an output file.

    Args:
        path: A JSONL output file, which may not exist yet.

    Returns:
        The set of job ids in the file.
    """
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as stream:
        return {json.loads(line)["id"] for line in stream
                if line.strip()}


def run_stage(name: str, jobs: list[tuple[str, str]], make_row,
              path: pathlib.Path, model, tokenizer, batch_size: int,
              max_new_tokens: int) -> None:
    """Runs one stage in batches and appends a row per finished job.

    Args:
        name: Stage name for progress lines.
        jobs: (chunk id, prompt) pairs still to run.
        make_row: Function of (chunk id, reply) returning the row to write.
        path: Output JSONL file, appended to.
        model: The loaded generator.
        tokenizer: Its tokenizer.
        batch_size: Prompts per generate() call.
        max_new_tokens: Generation limit per reply.
    """
    jobs = sorted(jobs, key=lambda job: len(job[1]))  # Less padding.
    start = time.perf_counter()
    for first in range(0, len(jobs), batch_size):
        batch = jobs[first:first + batch_size]
        replies = chat(model, tokenizer, [prompt for _, prompt in batch],
                       max_new_tokens)
        with path.open("a", encoding="utf-8", newline="\n") as stream:
            for (chunk_id, _), reply in zip(batch, replies):
                stream.write(json.dumps(make_row(chunk_id, reply),
                                        ensure_ascii=False) + "\n")
        finished = first + len(batch)
        minutes = (time.perf_counter() - start) / 60
        print(f"{name}: {finished}/{len(jobs)} jobs, {minutes:.1f} min",
              flush=True)


def main() -> None:
    """Runs generation, then judging, for the selected excerpts."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=0,
                        help="seeded sample of this many excerpts (pilot)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--model", default=GENERATOR_ID)
    parser.add_argument("--device", default="cuda",
                        help="cpu only for a smoke test with a small model")
    args = parser.parse_args()

    chunks = load_excerpts()
    selected = sorted(chunks)
    if args.limit:
        # Seeded PRNG only for a reproducible pilot sample.
        selected = sorted(random.Random(SEED).sample(  # NOSONAR
            selected, args.limit))
    print(f"Excerpts: {len(chunks)} | selected: {len(selected)}"
          f" | generator: {args.model}", flush=True)

    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map=args.device).eval()
    GENERATED_PATH.parent.mkdir(parents=True, exist_ok=True)

    def generated_row(chunk_id: str, reply: str) -> dict:
        """Builds the output row of one generation reply."""
        chunk = chunks[chunk_id]
        return {"id": chunk_id, "chunk_id": chunk_id,
                "topic": chunk["topic"],
                "source": chunk["source"], "model": args.model,
                "pairs": clean_pairs(parse_json(reply)), "raw": reply}

    done = done_ids(GENERATED_PATH)
    run_stage("generate", [
        (chunk_id, GENERATION_PROMPT.format(
            source=chunks[chunk_id]["text"], forms=question_forms(chunk_id)))
        for chunk_id in selected if chunk_id not in done],
        generated_row, GENERATED_PATH, model, tokenizer, args.batch_size,
        GENERATE_TOKENS)

    with GENERATED_PATH.open(encoding="utf-8") as stream:
        generated = {row["chunk_id"]: row for row in map(json.loads, stream)
                     if row["chunk_id"] in selected and row["pairs"]}

    def judged_row(job_id: str, reply: str) -> dict:
        """Builds the output row of one judge reply."""
        chunk_id, index = job_id.rsplit("#", 1)
        return {"id": job_id, "chunk_id": chunk_id, "index": int(index),
                "model": args.model, "verdict": parse_json(reply),
                "raw": reply}

    done = done_ids(JUDGED_PATH)
    run_stage("judge", [
        (f"{chunk_id}#{index}", JUDGE_PROMPT.format(
            source=chunks[chunk_id]["text"],
            pair=json.dumps(pair, ensure_ascii=False, indent=1)))
        for chunk_id, row in generated.items()
        for index, pair in enumerate(row["pairs"])
        if f"{chunk_id}#{index}" not in done],
        judged_row, JUDGED_PATH, model, tokenizer, args.batch_size,
        JUDGE_TOKENS)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
