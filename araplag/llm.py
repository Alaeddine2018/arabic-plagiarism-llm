"""Zero-shot verification: the LLM is asked whether passage (a) was taken from passage (b), and the
answer is read from the next-token logits (log P(yes) - log P(no)), without generating text."""
import time

import numpy as np

MODELS = {
    "allam": "ALLaM-AI/ALLaM-7B-Instruct-preview",
    "qwen": "Qwen/Qwen2.5-7B-Instruct",
    "llama": "meta-llama/Llama-3.1-8B-Instruct",
    "jais": "inception42/jais-family-6p7b-chat",
}

PROMPT = ("هل المقطع (أ) منقول من المقطع (ب)، سواء نُقل حرفياً أو بعد إعادة صياغته أو تغيير ترتيب كلماته أو عباراته "
          "أو استبدال بعض كلماته بمرادفاتها؟ أجب بكلمة واحدة فقط: نعم أو لا.\n\n(أ): {a}\n\n(ب): {b}")

# Jais has no chat template in its tokenizer; this is the format given on its model card.
JAIS_TEMPLATE = ("### Instruction: اسمك \"جيس\" وسميت على اسم جبل جيس اعلى جبل في الامارات. تم بنائك بواسطة Inception في "
                 "الإمارات. أنت مساعد مفيد ومحترم وصادق. أكمل المحادثة بين [|Human|] و[|AI|] :\n### Input: [|Human|] {q}\n"
                 "### Response: [|AI|]")


def cut(text, n):
    w = text.split()
    return " ".join(w[:n]) + (" …" if len(w) > n else "")


class Verifier:
    def __init__(self, key, token=None, log=print):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.key, self.log = torch, key, log
        repo = MODELS[key]
        remote = key == "jais"
        self.tok = AutoTokenizer.from_pretrained(repo, token=token, trust_remote_code=remote)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        n_gpu = torch.cuda.device_count()
        dtype_arg = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
        self.m = AutoModelForCausalLM.from_pretrained(
            repo, token=token, device_map="auto", max_memory={i: "13GiB" for i in range(n_gpu)},
            trust_remote_code=remote, **{dtype_arg: torch.float16}).eval()

        first = lambda words: sorted({self.tok.encode(w, add_special_tokens=False)[0] for w in words})
        self.yes = first(["نعم", " نعم", "Yes", " Yes", "yes"])
        self.no = first(["لا", " لا", "No", " No", "no"])
        assert not set(self.yes) & set(self.no), "the first tokens of yes and no collide"
        self.chat = getattr(self.tok, "chat_template", None) is not None and key != "jais"
        log(f"{key}: {repo} on {n_gpu} GPU(s), yes ids {self.yes}, no ids {self.no}, chat template {self.chat}")

    def prompt(self, a, b):
        q = PROMPT.format(a=cut(a, 70), b=cut(b, 150))
        if self.key == "jais":
            return JAIS_TEMPLATE.format(q=q)
        if self.chat:
            return self.tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        return q + "\nالجواب:"

    def score(self, units, max_tokens=6144, max_batch=32):
        torch = self.torch
        texts = [self.prompt(u["a_text"], u["b_text"]) for u in units]
        lens = [len(self.tok.encode(t, add_special_tokens=False)) for t in texts]
        order = np.argsort(lens)[::-1]          # longest first, batches sized by token budget
        out = np.zeros(len(texts), dtype=np.float32)
        dev = next(self.m.parameters()).device
        i, done, t0 = 0, 0, time.time()
        while i < len(order):
            bs = max(1, min(max_batch, max_tokens // (lens[order[i]] + 8)))
            idx = order[i:i + bs]
            enc = self.tok([texts[j] for j in idx], return_tensors="pt", padding=True,
                           add_special_tokens=not self.chat).to(dev)
            with torch.no_grad():
                try:
                    logits = self.m(**enc, logits_to_keep=1).logits[:, -1, :]
                except TypeError:       # older models without logits_to_keep
                    logits = self.m(**enc).logits[:, -1, :]
                lp = torch.log_softmax(logits.float(), -1)
                s = torch.logsumexp(lp[:, self.yes], -1) - torch.logsumexp(lp[:, self.no], -1)
            out[idx] = s.cpu().numpy()
            i += bs
            done += len(idx)
            if done % 2000 < bs:
                rate = done / (time.time() - t0)
                self.log(f"{self.key}: {done}/{len(order)} units, {rate:.1f}/s, ~{(len(order) - done) / rate / 60:.0f} min left")
        return out
