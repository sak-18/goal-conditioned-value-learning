import os
import torch
from typing import List, Any, Optional
from transformers import AutoConfig, AutoModelForSequenceClassification
from vllm.logger import init_logger

logger = init_logger(__name__)

# Global plugin config (populated by main script)
PLUGIN_CFG: dict = {}

class ValueScorer:
    def __init__(self, critic_path: str, pad_token_id: int, dtype: torch.dtype,
                 device: str, cand_chunk: int) -> None:
        logger.info("[ValueScorer] Initializing…")
        self.device = torch.device(device)
        self.cand_chunk = cand_chunk

        cfg = AutoConfig.from_pretrained(critic_path)
        cfg.num_labels = 1
        cfg.problem_type = "regression"
        cfg.pad_token_id = pad_token_id

        self.model = (
            AutoModelForSequenceClassification.from_pretrained(
                critic_path,
                config=cfg,
                torch_dtype=dtype,
                low_cpu_mem_usage=True
            )
            .eval()
            .to(self.device)
        )
        logger.info("[ValueScorer] Critic loaded on %s", self.device)

    @torch.inference_mode()
    def score_prefixes_and_candidates(self,
                                      prefixes: List[List[int]],
                                      cand_ids: torch.Tensor) -> torch.Tensor:
        if cand_ids.numel() == 0:
            return torch.zeros_like(cand_ids, dtype=self.model.dtype, device=self.device)

        B, K = cand_ids.shape
        seqs: List[List[int]] = []
        for b in range(B):
            pref = prefixes[b]
            for k in range(K):
                seqs.append(pref + [int(cand_ids[b, k])])

        vals = self._forward_sequences(seqs)
        return vals.view(B, K)

    def _forward_sequences(self, seqs: List[List[int]]) -> torch.Tensor:
        pad = self.model.config.pad_token_id
        N = len(seqs)
        out_vals = torch.empty(N, dtype=self.model.dtype, device=self.device)
        bs = self.cand_chunk

        for s in range(0, N, bs):
            chunk = seqs[s : s + bs]
            maxlen = max(len(x) for x in chunk)
            input_ids = torch.full((len(chunk), maxlen), pad,
                                   dtype=torch.long, device=self.device)
            attn = torch.zeros_like(input_ids)
            for i, x in enumerate(chunk):
                L = len(x)
                input_ids[i, :L] = torch.tensor(x, dtype=torch.long, device=self.device)
                attn[i, :L] = 1

            out = self.model(input_ids=input_ids, attention_mask=attn, return_dict=True)
            out_vals[s : s + len(chunk)] = out.logits.squeeze(-1)

        return out_vals


class ValueLogitsProcessor:
    def __init__(self, scorer: ValueScorer, top_k: int, lam: float) -> None:
        logger.info(f"[ValueLogitsProcessor] init OK. top_k={top_k} λ={lam}")
        self.scorer = scorer
        self.top_k = top_k
        self.lam = lam

    def update_state(self,
                     batch_update: Optional[Any] = None,
                     token_ids: Optional[torch.Tensor] = None,
                     seq_lens: Optional[torch.Tensor] = None) -> None:
        logger.debug("[ValueLogitsProcessor] update_state called: batch_update=%s", batch_update)

    def __call__(self, logits: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        logger.debug("[ValueLogitsProcessor] __call__ fired")
        B, V = logits.shape

        rs = kwargs.get("request_states", None)
        if rs is None or len(rs) != B:
            logger.warning("[ValueLogitsProcessor] request_states missing or mismatch; skipping shaping")
            return logits

        prefixes: List[List[int]] = []
        for st in rs:
            p = list(getattr(st, "prompt_token_ids", []) or [])
            o = list(getattr(st, "output_token_ids", []) or [])
            prefixes.append(p + o)

        k = min(self.top_k, V)
        _, topk_ids = torch.topk(logits, k = k, dim = -1)
        values = self.scorer.score_prefixes_and_candidates(prefixes, topk_ids)
        logits.scatter_add_(1, topk_ids, self.lam * values)

        if os.environ.get("VAS_DEBUG", "0") == "1":
            logger.debug("==== DEBUG VALUE‑SHAPING ====")
            logger.debug("prefix: %s", prefixes[0])
            logger.debug("top‑k ids: %s", topk_ids[0].tolist())
            logger.debug("values: %s", values[0].tolist())
            logger.debug("============================")

        return logits


def build_logits_processor() -> ValueLogitsProcessor:
    logger.info("[PLUGIN] build_logits_processor CALLED in worker")
    cfg = PLUGIN_CFG
    scorer = ValueScorer(
        critic_path=cfg["critic_path"],
        pad_token_id=cfg["pad_token_id"],
        dtype=cfg["dtype"],
        device=cfg["device"],
        cand_chunk=cfg["cand_chunk"],
    )
    return ValueLogitsProcessor(scorer=scorer,
                                top_k=cfg["top_k"],
                                lam=cfg["lam"])
