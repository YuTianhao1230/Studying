"""Deterministic Chinese n-gram BM25, optional real dense retrieval and RRF."""

from collections import Counter
import math
import re

TOKENIZER_VERSION = "han-unigram-bigram-ascii:v1"
TOPICS = {"labor": "求职、工资与离职", "rental": "租房、押金与退租",
          "consumer": "购物、退款与预付消费", "loan": "借款、利息与保证"}
TOPIC_HINTS = {"labor": ("工资", "离职", "公司", "辞退", "劳动", "社保", "加班"),
               "rental": ("房东", "租房", "租金", "押金", "退租"),
               "consumer": ("网购", "退款", "商家", "购物", "充值", "预付", "商品"),
               "loan": ("借款", "借钱", "利息", "欠钱", "借条", "保证人")}


def tokens(text):
    result = []
    for run in re.findall(r"[\u3400-\u9fff]+|[a-zA-Z0-9]+", text.lower()):
        if re.fullmatch(r"[\u3400-\u9fff]+", run):
            result.extend(run)
            result.extend(run[i:i+2] for i in range(len(run)-1))
        else:
            result.append(run)
    return result


def detect_topic(question):
    scores = {key: sum(word in question for word in words) for key, words in TOPIC_HINTS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] else None


class Retriever:
    def __init__(self, corpus, dense=None, reranker=None):
        self.corpus, self.dense, self.reranker = corpus, dense, reranker
        self.ids = list(corpus.articles)
        self.texts = [self.text(corpus.articles[key]) for key in self.ids]
        self.counts = [Counter(tokens(text)) for text in self.texts]
        self.lengths = [sum(counter.values()) for counter in self.counts]
        self.average = sum(self.lengths) / max(len(self.ids), 1)
        frequencies = Counter(term for counter in self.counts for term in counter)
        self.idf = {term: math.log(1 + (len(self.ids)-count+.5)/(count+.5)) for term, count in frequencies.items()}
        self.embeddings = dense.encode(self.texts) if dense and self.texts else None

    @staticmethod
    def text(article):
        return f"{article['law_title']} 第{article['article_number']}条 {article['topic']}\n" + "\n".join(article["paragraphs"])

    def search(self, query, top_k=6, topic=None, snapshot_id=None):
        self.corpus.check_snapshot(snapshot_id)
        if not isinstance(query, str) or not query.strip() or len(query) > 8000:
            raise ValueError("query_must_be_1_to_8000_characters")
        if type(top_k) is not int or not 1 <= top_k <= 30:
            raise ValueError("top_k_must_be_1_to_30")
        if topic is not None and topic not in TOPICS:
            raise ValueError("unknown_topic")
        ranked = []
        for index, counter in enumerate(self.counts):
            article = self.corpus.articles[self.ids[index]]
            # Retain national/general civil rules alongside topic-specific seeds.
            if topic and article["topic"] not in (TOPICS[topic], "基本权利与民事基础"):
                continue
            score = 0.0
            for term in set(tokens(query)):
                count = counter[term]
                denominator = count + 1.5 * (1-.75+.75*self.lengths[index]/max(self.average, 1))
                if count:
                    score += self.idf.get(term, 0) * count * 2.5 / denominator
            if score > 0:
                ranked.append((index, score))
        ranked.sort(key=lambda item: (-item[1], self.ids[item[0]]))
        lexical = ranked[:30]
        fused = {index: 1/(60+rank) for rank, (index, _) in enumerate(lexical, 1)}
        dense_scores = {}
        if self.embeddings is not None:
            vector = self.dense.encode([query])[0]
            allowed = [i for i, key in enumerate(self.ids) if not topic or self.corpus.articles[key]["topic"] in (TOPICS[topic], "基本权利与民事基础")]
            dense_rank = sorted(((i, float(self.embeddings[i] @ vector)) for i in allowed), key=lambda item: (-item[1], self.ids[item[0]]))[:30]
            for rank, (index, score) in enumerate(dense_rank, 1):
                fused[index] = fused.get(index, 0)+1/(60+rank)
                dense_scores[index] = score
        candidates = sorted(fused, key=lambda i: (-fused[i], self.ids[i]))[:20]
        rerank_scores = {}
        if self.reranker and candidates:
            rerank_scores = dict(zip(candidates, self.reranker.score(query, [self.texts[i] for i in candidates])))
            candidates.sort(key=lambda i: (-rerank_scores[i], -fused[i], self.ids[i]))
        lexical_scores = dict(lexical)
        return [{"article": self.corpus.get(self.ids[index]), "snapshot_id": self.corpus.snapshot_id,
                 "bm25_score": lexical_scores.get(index), "dense_score": dense_scores.get(index),
                 "rrf_score": fused[index], "reranker_score": rerank_scores.get(index)}
                for index in candidates[:top_k]]
