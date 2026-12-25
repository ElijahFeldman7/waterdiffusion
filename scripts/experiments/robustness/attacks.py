"""Local text transformations. All models run on the experiment host."""
import re
from collections import Counter

import numpy as np
import torch

LOCAL_ATTACKS = ("deletion", "insertion", "substitution", "context_substitution")
PARAPHRASES = ("dipper_60_0", "dipper_80_20", "instruction", "back_translation")
SEVERITIES = (0, 10, 20, 30, 40)
DIPPER_MODEL = "kalpeshk2011/dipper-paraphraser-xxl"
DIPPER_TOKENIZER = "google/t5-v1_1-xxl"
MLM_MODEL = "bert-large-uncased"
INSTRUCTION_MODEL = "Qwen/Qwen2.5-7B-Instruct"
TRANSLATION_MODELS = ("Helsinki-NLP/opus-mt-en-zh", "Helsinki-NLP/opus-mt-zh-en")
PARAPHRASE_PROMPT = "Rewrite the passage in different words while preserving all factual content, meaning, and level of detail. Return only the rewritten passage.\n\n"


def edit_vocabulary(texts):
    counts = Counter(word.lower() for text in texts for word in re.findall(r"\b[A-Za-z]+\b", text))
    return sorted(word for word, count in counts.items() if count >= 2)


def random_word(vocabulary, rng, original=""):
    choices = len(vocabulary)
    if choices < 2:
        raise ValueError("Need at least two words in the independent negative vocabulary")
    word = vocabulary[rng.integers(choices)]
    while word.casefold() == original.casefold():
        word = vocabulary[rng.integers(choices)]
    return word


def local_edit(text, attack, severity, rng, vocabulary, editor=None):
    spans = list(re.finditer(r"\S+", text))
    budget = int(np.floor(len(spans) * severity / 100 + 0.5))
    if not budget:
        return text, 0, 0
    # Draw without replacement, with the same seed for each method's response.
    eligible = editor.eligible(spans) if attack == "context_substitution" else np.arange(
        len(spans) + (attack == "insertion"))
    selected = sorted(rng.choice(eligible, min(budget, len(eligible)), replace=False))
    replacement = editor(text, spans, selected) if attack == "context_substitution" else {}
    edits = []
    for i in selected:
        if attack == "insertion":
            pos = spans[i].start() if i < len(spans) else spans[-1].end()
            word = random_word(vocabulary, rng)
            edits.append((pos, pos, word + " " if i < len(spans) else " " + word))
            continue
        span = spans[i]
        if attack == "deletion":
            end = spans[i + 1].start() if i + 1 < len(spans) else span.end()
            edits.append((span.start(), end, ""))
        elif attack == "substitution":
            edits.append((span.start(), span.end(), random_word(vocabulary, rng, span.group())))
        elif i in replacement and replacement[i] != span.group():
            edits.append((span.start(), span.end(), replacement[i]))
    for start, end, new in reversed(edits):
        text = text[:start] + new + text[end:]
    return text, budget, len(edits)


class ContextSubstitution:
    def __init__(self, device, skip_original=False):
        from nltk.corpus import wordnet
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        wordnet.ensure_loaded()
        self.wordnet = wordnet
        # By default a word is left unedited when the model predicts it. With
        # skip_original the next-best word is used, so edit budgets are met.
        self.skip_original = skip_original
        self.eligible_cache = {}
        self.tokenizer = AutoTokenizer.from_pretrained(MLM_MODEL)
        self.model = AutoModelForMaskedLM.from_pretrained(MLM_MODEL).to(device).eval()
        self.device = device

    def replaceable(self, word):
        word = word.lower()
        if word not in self.eligible_cache:
            self.eligible_cache[word] = bool(self.wordnet.synsets(word))
        return self.eligible_cache[word]

    def eligible(self, spans):
        indices = []
        for i, span in enumerate(spans):
            match = re.fullmatch(r"([^\w]*)([A-Za-z]+)([^\w]*)", span.group())
            if match and self.replaceable(match[2]):
                indices.append(i)
        return indices

    @torch.no_grad()
    def __call__(self, text, spans, selected):
        tokenizer = self.tokenizer
        candidates = []
        for i in selected:
            span = spans[i]
            match = re.fullmatch(r"([^\w]*)([A-Za-z]+)([^\w]*)", span.group())
            if not match:
                continue
            left = tokenizer.encode(text[:span.start()] + match[1], add_special_tokens=False)[-120:]
            right = tokenizer.encode(match[3] + text[span.end():], add_special_tokens=False)[:120]
            ids = [tokenizer.cls_token_id] + left + [tokenizer.mask_token_id] + right + [tokenizer.sep_token_id]
            candidates.append((i, match, ids, len(left) + 1))
        replacements = {}
        for start in range(0, len(candidates), 16):
            chunk = candidates[start:start + 16]
            inputs = tokenizer.pad({"input_ids": [c[2] for c in chunk]}, return_tensors="pt").to(self.device)
            logits = self.model(**inputs).logits[torch.arange(len(chunk), device=self.device), [c[3] for c in chunk]]
            for (i, match, _, _), top in zip(chunk, logits.topk(50).indices.tolist()):
                for word in tokenizer.convert_ids_to_tokens(top):
                    if re.fullmatch(r"[A-Za-z]+", word):
                        if word.lower() == match[2].lower():
                            if self.skip_original:
                                continue
                            break
                        if match[2].isupper():
                            word = word.upper()
                        elif match[2].istitle():
                            word = word.title()
                        replacements[i] = match[1] + word + match[3]
                        break
        return replacements


class Seq2Seq:
    def __init__(self, model, device, tokenizer=None):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer or model)
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model, torch_dtype=dtype).to(device).eval()
        self.device = device

    @torch.no_grad()
    def generate(self, text, **options):
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        ids = self.model.generate(**inputs, **options)
        return self.tokenizer.decode(ids[0], skip_special_tokens=True).strip()

    def translate(self, text):
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        chunks = [self.tokenizer.decode(ids[i:i + 384], skip_special_tokens=True) for i in range(0, len(ids), 384)]
        return " ".join(self.generate(chunk, max_new_tokens=512, num_beams=4, do_sample=False) for chunk in chunks)


class Dipper:
    def __init__(self, device, lex, order):
        self.engine = Seq2Seq(DIPPER_MODEL, device, DIPPER_TOKENIZER)
        self.lex, self.order = lex, order

    def __call__(self, text):
        # Process multi-sentence windows to allow sentence reordering.
        sentences = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
        output = []
        for i in range(0, len(sentences), 3):
            window = " ".join(sentences[i:i + 3])
            prefix = " ".join(output)
            prompt = f"lexical = {100 - self.lex}, order = {100 - self.order} {prefix} <sent> {window} </sent>"
            output.append(self.engine.generate(prompt, max_new_tokens=512, do_sample=True, top_p=0.75, top_k=0))
        return " ".join(output)


class InstructionParaphrase:
    def __init__(self, device):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(INSTRUCTION_MODEL)
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(INSTRUCTION_MODEL, torch_dtype=dtype).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, text):
        chat = self.tokenizer.apply_chat_template([{"role": "user", "content": PARAPHRASE_PROMPT + text}],
                                                    tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(chat, add_special_tokens=False, return_tensors="pt").to(self.device)
        sequence = self.model.generate(**inputs, do_sample=False, max_new_tokens=1024)
        return self.tokenizer.decode(sequence[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()


class BackTranslation:
    def __init__(self, device):
        self.en_zh, self.zh_en = [Seq2Seq(model, device) for model in TRANSLATION_MODELS]

    def __call__(self, text):
        return self.zh_en.translate(self.en_zh.translate(text))


def load_editor(attack, device):
    if attack == "context_substitution":
        return ContextSubstitution(device)
    if attack.startswith("dipper_"):
        _, lex, order = attack.split("_")
        return Dipper(device, int(lex), int(order))
    if attack == "instruction":
        return InstructionParaphrase(device)
    if attack == "back_translation":
        return BackTranslation(device)
    return None
