import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .index import device, terms


class Retriever:
    def __init__(self, cfg, sizes):
        source = cfg["qwen"]
        self.tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            source, local_files_only=True, dtype=torch.bfloat16 if device().type == "cuda" else torch.float32)
        self.cfg = cfg
        old_size = self.model.config.vocab_size
        self.levels = []
        for level, size in enumerate(sizes, 1):
            tokens = [f"<sid{level}_{number}>" for number in range(size)]
            if self.tokenizer.add_tokens(tokens, special_tokens=True) != size:
                raise ValueError("SID tokens already exist in the base tokenizer.")
            self.levels.append(torch.tensor(self.tokenizer.convert_tokens_to_ids(tokens), device=device()))
        self.model.resize_token_embeddings(max(old_size, len(self.tokenizer)), mean_resizing=False)
        # Give every added token a reproducible initialization, including IDs within model padding.
        with torch.no_grad():
            weight = self.model.get_input_embeddings().weight
            for ids in self.levels:
                weight[ids.cpu()] = torch.empty(len(ids), weight.shape[1]).normal_(std=0.02).to(weight.dtype)
        self.model.to(device())
        self.token_ids = [level.tolist() for level in self.levels]
        self.prefix = {task: self.tokenizer.encode(label, add_special_tokens=False)
                       for task, label in (("query", "查询："), ("title", "商品标题："))}
        self.suffix = self.tokenizer.encode("\n商品SID：", add_special_tokens=False)
        if cfg.get("v3_index"):
            self.history_labels = [self.tokenizer.encode(label, add_special_tokens=False)
                                   for label in ("\n点击历史：", "\n购买历史：")]
            self.empty_history = self.tokenizer.encode("无", add_special_tokens=False)

    def context_tokens(self, row, book):
        profile = f"\n性别：{row['gender'] or '未知'}\n年龄组：{row['age'] or '未知'}"
        tokens = self.tokenizer.encode(profile, add_special_tokens=False)
        for label, key in zip(self.history_labels, ("click_history", "purchase_history")):
            tokens.extend(label)
            history = [book.encode(index, ()) for item in row[key] if (index := book.row(item)) is not None]
            tokens.extend([self.token_ids[level][value] for sid in history
                           for level, value in enumerate(sid)] or self.empty_history)
        return tokens

    def inputs(self, texts, tasks, labels=None, contexts=None):
        core = self.tokenizer(texts, truncation=True, max_length=self.cfg["query_tokens"],
                              add_special_tokens=False)["input_ids"]
        if contexts is None:
            contexts = [()] * len(core)
        prompts = [self.prefix[task] + ids + list(context) + self.suffix
                   for task, ids, context in zip(tasks, core, contexts, strict=True)]
        if labels is not None:
            prompts = [prompt + [self.token_ids[level][value] for level, value in enumerate(sid[:-1])]
                       for prompt, sid in zip(prompts, labels)]
        batch = self.tokenizer.pad({"input_ids": prompts}, return_tensors="pt").to(device())
        batch["position_ids"] = (batch["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        return batch

    def logits(self, hidden, level):
        weight = self.model.get_output_embeddings().weight.index_select(0, self.levels[level])
        return F.linear(hidden, weight).float()

    def target_loss(self, texts, tasks, labels, contexts=None):
        batch = self.inputs(texts, tasks, labels, contexts)
        hidden = self.model.model(**batch, use_cache=False).last_hidden_state[:, -len(self.levels):]
        target = torch.as_tensor(labels, device=device())
        losses = [F.cross_entropy(self.logits(hidden[:, level], level), target[:, level], reduction="none")
                  for level in range(len(self.levels))]
        return torch.stack(losses).mean(dim=0)

    def packed_target_loss(self, queries, contexts, groups):
        """Evaluate distinct SID prefixes once per request, with sibling attention blocked."""
        prompt_ids = self.tokenizer(queries, truncation=True, max_length=self.cfg["query_tokens"],
                                    add_special_tokens=False)["input_ids"]
        packed, positions, parents = [], [], []
        locations = [[], [], []]
        targets, lookup = [], []
        for row, (text, context, labels) in enumerate(zip(prompt_ids, contexts, groups, strict=True)):
            prompt = self.prefix["query"] + text + list(context) + self.suffix
            prompt_length = len(prompt)
            first = dict.fromkeys(sid[0] for sid in labels)
            second = dict.fromkeys(sid[:2] for sid in labels)
            first_rows = {value: i for i, value in enumerate(first)}
            second_rows = {value: i for i, value in enumerate(second)}
            start_second = prompt_length + len(first)
            offsets = [len(path) for path in locations]
            locations[0].append((row, prompt_length - 1))
            locations[1].extend((row, prompt_length + i) for i in range(len(first)))
            locations[2].extend((row, start_second + i) for i in range(len(second)))
            targets.extend(labels)
            lookup.extend((offsets[0], offsets[1] + first_rows[a], offsets[2] + second_rows[a, b])
                          for a, b, _ in labels)
            packed.append(prompt + [self.token_ids[0][a] for a in first] +
                          [self.token_ids[1][b] for _, b in second])
            positions.append(list(range(prompt_length)) + [prompt_length] * len(first) +
                             [prompt_length + 1] * len(second))
            parents.append((prompt_length, start_second, [prompt_length + first_rows[a] for a, _ in second]))
        width = max(map(len, packed))
        ids = np.full((len(packed), width), self.tokenizer.pad_token_id, dtype=np.int64)
        position_ids = np.zeros_like(ids)
        attention = np.zeros((len(packed), 1, width, width), dtype=bool)
        for row, (tokens, pos, parent) in enumerate(zip(packed, positions, parents, strict=True)):
            length = len(tokens)
            prompt_length, start_second, first_positions = parent
            ids[row, :length] = tokens
            position_ids[row, :length] = pos
            mask = attention[row, 0]
            mask[:, :prompt_length] = True
            mask[:prompt_length, :prompt_length] = np.tri(prompt_length, dtype=bool)
            mask[np.arange(prompt_length, length), np.arange(prompt_length, length)] = True
            mask[np.arange(start_second, length), first_positions] = True
        attention = torch.as_tensor(attention, device=device())
        if self.model.config._attn_implementation == "eager":
            attention = torch.zeros(attention.shape, device=device(), dtype=self.model.dtype).masked_fill(
                ~attention, torch.finfo(self.model.dtype).min)
        hidden = self.model.model(input_ids=torch.as_tensor(ids, device=device()),
                                  position_ids=torch.as_tensor(position_ids, device=device()),
                                  attention_mask=attention, use_cache=False).last_hidden_state
        targets = torch.as_tensor(targets, device=device())
        lookup = torch.as_tensor(lookup, device=device())
        losses = []
        for level, path in enumerate(locations):
            batch_positions, token_positions = torch.as_tensor(path, device=device()).unbind(dim=-1)
            scores = F.log_softmax(self.logits(hidden[batch_positions, token_positions], level), dim=-1)
            losses.append(-scores[lookup[:, level], targets[:, level]])
        return torch.stack(losses).mean(dim=0)

    @torch.inference_mode()
    def search(self, texts, book, beams, contexts=None):
        batch = self.inputs(texts, ["query"] * len(texts), contexts=contexts)
        result = self.model.model(**batch, use_cache=True)
        attention = batch["attention_mask"]
        position = batch["position_ids"][:, -1:]
        cache = result.past_key_values
        def advance(tokens, parent):
            nonlocal attention, position
            cache.batch_select_indices(parent)
            attention = attention.index_select(0, parent)
            attention = F.pad(attention, (0, 1), value=1)
            position = position.index_select(0, parent) + 1
            output = self.model.model(input_ids=tokens.reshape(-1, 1), attention_mask=attention,
                                      position_ids=position, past_key_values=cache, use_cache=True)
            return output.last_hidden_state[:, -1]

        hidden = result.last_hidden_state[:, -1]
        first, second, final = beams
        if len(book.sizes) == 4:
            return self.search_residual(hidden, advance, book, (first, second, final, final))
        logits = F.log_softmax(self.logits(hidden, 0), dim=-1)
        scores, categories = logits.topk(min(first, book.sizes[0]), dim=-1)
        n, parents = categories.shape
        parent = torch.arange(n, device=device()).repeat_interleave(parents)
        offsets = torch.as_tensor(book.category_offsets, device=device())
        cluster_start = offsets[categories]
        cluster_count = offsets[categories + 1] - cluster_start
        hidden = advance(self.levels[0][categories], parent)
        scores2 = F.log_softmax(self.logits(hidden, 1), dim=-1).reshape(n, parents, -1)
        codes = torch.arange(scores2.shape[-1], device=device())
        scores2 = (scores2 + scores.unsqueeze(-1)).masked_fill(codes >= cluster_count.unsqueeze(-1), -torch.inf)
        scores, flat = scores2.flatten(1).topk(min(second, scores2.shape[1] * scores2.shape[2]), dim=-1)
        parent_local = flat // scores2.shape[-1]
        second_codes = flat % scores2.shape[-1]
        groups = cluster_start.gather(1, parent_local) + second_codes
        groups = groups.masked_fill(~scores.isfinite(), 0)
        parent = (torch.arange(n, device=device())[:, None] * parents + parent_local).flatten()
        hidden = advance(self.levels[1][second_codes], parent)

        lengths = torch.as_tensor(book.rank_counts, device=device())
        scores3 = F.log_softmax(self.logits(hidden, 2), dim=-1).reshape(n, groups.shape[1], -1)
        ranks = torch.arange(scores3.shape[-1], device=device())
        scores3 = (scores3 + scores.unsqueeze(-1)).masked_fill(ranks >= lengths[groups].unsqueeze(-1), -torch.inf)
        scores, flat = scores3.flatten(1).topk(min(final, scores3.shape[1] * scores3.shape[2]), dim=-1)
        group_tensor = groups.gather(1, flat // scores3.shape[-1])
        rank_tensor = flat % scores3.shape[-1]
        scores = scores.cpu().numpy()
        decoded = []
        for query, group_row, ranks_row, scores_row in zip(texts, group_tensor.cpu().tolist(),
                                                            rank_tensor.cpu().tolist(), scores.tolist()):
            # Sorting ties explicitly makes the returned order stable for the selected beam.
            query_terms = frozenset(terms(query))
            valid = [(item, score, book.branch(query_terms, group))
                     for group, rank, score in zip(group_row, ranks_row, scores_row) if score != -float("inf")
                     for item in book.decode_items(group, rank, query_terms)]
            unique = {item: (item, score, branch) for item, score, branch in valid}
            decoded.append(sorted(unique.values(), key=lambda result: (-result[1], result[0]))[:final])
        return decoded

    def search_residual(self, hidden, advance, book, beams):
        children_tables = book.search_tables[:-1]
        counts = book.search_tables[-1]
        queries = torch.arange(len(hidden), device=hidden.device)[:, None]
        nodes = torch.zeros_like(queries)
        scores = hidden.new_zeros(nodes.shape, dtype=torch.float32)
        for level, children_table in enumerate(children_tables):
            n, parents = nodes.shape
            children = children_table[nodes]
            log_probs = F.log_softmax(self.logits(hidden, level), dim=-1).reshape(n, parents, -1)
            candidates = (log_probs + scores.unsqueeze(-1)).masked_fill(children < 0, -torch.inf)
            flat = candidates.flatten(1)
            scores, chosen = flat.topk(min(beams[level], flat.shape[1]), dim=-1)
            codes = chosen % book.sizes[level]
            parent = chosen // book.sizes[level]
            nodes = children[queries, parent, codes].clamp_min(0)
            hidden = advance(self.levels[level][codes], (queries * parents + parent).flatten())

        n, parents = nodes.shape
        log_probs = F.log_softmax(self.logits(hidden, 3), dim=-1).reshape(n, parents, -1)
        suffixes = torch.arange(book.sizes[3], device=hidden.device)
        candidates = (log_probs + scores.unsqueeze(-1)).masked_fill(
            suffixes >= counts[nodes].unsqueeze(-1), -torch.inf)
        flat = candidates.flatten(1)
        scores, chosen = flat.topk(min(beams[-1], flat.shape[1]), dim=-1)
        buckets = nodes.gather(1, chosen // book.sizes[3])
        suffixes = chosen % book.sizes[3]
        decoded = []
        for bucket_row, suffix_row, score_row in zip(buckets.tolist(), suffixes.tolist(), scores.tolist()):
            valid = [(book.decode(bucket, suffix), score, 0)
                     for bucket, suffix, score in zip(bucket_row, suffix_row, score_row) if score != -float("inf")]
            decoded.append(sorted(valid, key=lambda result: (-result[1], result[0])))
        return decoded


class ValueRanker(nn.Module):
    def __init__(self, hidden, title_dim):
        super().__init__()
        width = 128
        self.item = nn.Linear(3 * hidden + title_dim, width)
        self.prompt = nn.Linear(hidden, width)
        self.attention = nn.MultiheadAttention(width, num_heads=4, batch_first=True)
        self.score = nn.Sequential(nn.Linear(3 * width, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, retriever, texts, items, title_vectors):
        batch = retriever.inputs(texts, ["query"] * len(texts))
        hidden = retriever.model.model(**batch, use_cache=False).last_hidden_state.float()
        mask = batch["attention_mask"].bool()
        contextual = self.prompt(hidden)
        pooled = (contextual * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        values = retriever.model.get_input_embeddings()(items).float().flatten(-2)
        values = self.item(torch.cat([values, title_vectors], dim=-1))
        attention, _ = self.attention(values, contextual, contextual, key_padding_mask=~mask, need_weights=False)
        pooled = pooled.unsqueeze(1).expand(-1, values.shape[1], -1)
        return self.score(torch.cat([values, attention, pooled], dim=-1)).squeeze(-1)


class DualValueRanker(nn.Module):
    def __init__(self, hidden, item_dim, static_sizes):
        super().__init__()
        width = 128
        self.categories = nn.ModuleList(nn.Embedding(size, 16, padding_idx=0) for size in static_sizes)
        self.sid = nn.Sequential(nn.Linear(3 * hidden, width), nn.GELU())
        self.item = nn.Sequential(nn.Linear(width + item_dim + 16 * len(static_sizes), width), nn.GELU(),
                                  nn.Linear(width, width))
        self.prompt = nn.Linear(hidden, width)
        self.attention = nn.MultiheadAttention(width, num_heads=4, batch_first=True)
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(3 * width, width), nn.GELU(), nn.Linear(width, 1))
                                   for _ in range(2))

    def forward(self, retriever, texts, tokens, vectors, static, contexts):
        batch = retriever.inputs(texts, ["query"] * len(texts), contexts=contexts)
        hidden = retriever.model.model(**batch, use_cache=False).last_hidden_state.float()
        mask = batch["attention_mask"].bool()
        prompt = self.prompt(hidden)
        user = (prompt * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        sid = self.sid(retriever.model.get_input_embeddings()(tokens).float().flatten(-2))
        side = [table(static[..., i]) for i, table in enumerate(self.categories)]
        item = self.item(torch.cat([sid, vectors, *side], dim=-1))
        attention, _ = self.attention(item, prompt, prompt, key_padding_mask=~mask, need_weights=False)
        fused = torch.cat([attention, user.unsqueeze(1).expand_as(item), item], dim=-1)
        return torch.cat([head(fused) for head in self.heads], dim=-1)
