# Shows that BERT's pooler (pooler.dense) is not part of the all-MiniLM-L6-v2 SentenceTransformer embedding:
# the pipeline is Transformer -> mean Pooling over last_hidden_state -> Normalize, so the pooler output is unused.
#   1. after a real MNRL forward + backward, pooler.dense has no gradient while every other parameter has one
#   2. replacing pooler.dense's weights with random numbers leaves the embeddings bit-for-bit unchanged
# Usage: python diagnostics/check_pooler_unused.py
import torch
from sentence_transformers import SentenceTransformer, losses

model = SentenceTransformer("all-MiniLM-L6-v2", device="cuda")
print("SentenceTransformer pipeline:", [type(m).__name__ for m in model])

queries = ["Nikolaj Coster-Waldau worked with the Fox Broadcasting Company.", "Steve Wozniak designed homes."]
passages = ["Fox Broadcasting Company is an American commercial broadcast television network.",
            "Stephen Gary Wozniak is an American inventor and electronics engineer who co-founded Apple."]

def features(texts):
    return {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in model.preprocess(texts).items()}

# 1. gradients after one training step's forward + backward (same loss as the notebook)
loss_fn = losses.MultipleNegativesRankingLoss(model)
loss_fn([features(queries), features(passages)], None).backward()
with_grad, without_grad = [], []
for name, p in model.named_parameters():
    (without_grad if p.grad is None else with_grad).append(name)
print(f"\n1. parameter tensors: {len(with_grad) + len(without_grad)}   with gradient: {len(with_grad)}"
      f"   without gradient: {without_grad}")

# 2. embeddings before and after randomizing pooler.dense
model.eval()
with torch.no_grad():
    before = model.encode(queries + passages, convert_to_tensor=True)
    pooler = model[0].model.pooler.dense
    torch.manual_seed(0)
    pooler.weight.copy_(torch.randn_like(pooler.weight))
    pooler.bias.copy_(torch.randn_like(pooler.bias))
    after = model.encode(queries + passages, convert_to_tensor=True)
print(f"2. max |embedding change| after randomizing pooler.dense: {(before - after).abs().max().item()}"
      f"   identical: {torch.equal(before, after)}")
