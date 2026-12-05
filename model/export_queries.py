#!/usr/bin/env python3
"""Save real queries from a small language model, for running through the Verilog.

    python3 export_queries.py                 # SmolLM2-135M, Python documentation text
    python3 export_queries.py --selftest      # tiny random model, no download

Takes exactly the same queries as golden_real.py (same text, scales and positions) and
writes int8 queries, keys and values to real_queries.npz. Run it where torch is installed.
"""
import argparse

import numpy as np

from golden import head_scale
from golden_real import capture_all
from real_test import CTX


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--text")
    ap.add_argument("--contexts", type=int, default=8)
    ap.add_argument("--queries", type=int, default=4, help="positions per context, layer and head")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default="real_queries.npz")
    args = ap.parse_args()

    import torch
    torch.manual_seed(0)
    rng = np.random.default_rng(1)
    need = args.contexts + 1
    if args.selftest:
        from transformers import LlamaConfig, LlamaForCausalLM
        cfg = LlamaConfig(vocab_size=200, hidden_size=256, intermediate_size=256, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=CTX,
                          attn_implementation="eager")
        model = LlamaForCausalLM(cfg).eval()
        ids = torch.randint(0, 200, (need * CTX,))
        name = "random self-test model"
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32,
                                                     attn_implementation="eager").eval()
        if args.text:
            text = open(args.text, encoding="utf-8", errors="ignore").read()
        else:
            import pydoc_data.topics
            text = "\n".join(v for _, v in sorted(pydoc_data.topics.topics.items()))
        ids = torch.tensor(tok(text)["input_ids"])
        name = args.model
    starts = np.linspace(0, len(ids) - CTX, need).astype(int)

    cal = capture_all(model, ids[starts[0]:starts[0] + CTX][None], True)
    scales = [[127 / np.abs(x).max(axis=(1, 2)) for x in layer] for layer in cal]
    int8 = lambda x: np.clip(np.round(x), -127, 127).astype(np.int8)

    keys, values, m, ps, sq_, sk_, entry, pos, queries = ([] for _ in range(9))
    for c in range(1, need):
        data = capture_all(model, ids[starts[c]:starts[c] + CTX][None], False)
        for li, (q, k, v) in enumerate(data):
            sq, sk, sv = scales[li]
            if q.shape[2] != 64:
                raise SystemExit(f"the hardware needs head size 64, this model has {q.shape[2]}")
            for h in range(q.shape[0]):
                a, b = head_scale(sq[h], sk[h], 64)
                m.append(a); ps.append(b); sq_.append(sq[h]); sk_.append(sk[h])
                keys.append(int8(k[h] * sk[h])); values.append(int8(v[h] * sv[h]))
                qi = int8(q[h] * sq[h])
                for t in rng.integers(CTX // 2, CTX, args.queries):
                    entry.append(len(keys) - 1); pos.append(int(t)); queries.append(qi[t])
        print(f"context {c}/{args.contexts} captured", flush=True)

    np.savez(args.out, keys=np.stack(keys), values=np.stack(values), m=np.array(m), ps=np.array(ps),
             sq=np.array(sq_), sk=np.array(sk_), entry=np.array(entry), pos=np.array(pos),
             q=np.stack(queries), model=np.array(name), text=np.array(args.text or "default"))
    print(f"saved {args.out}: {len(queries)} queries from {len(keys)} (context, layer, head) caches")


if __name__ == "__main__":
    main()
