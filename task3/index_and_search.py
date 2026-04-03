from __future__ import annotations

import argparse
import os
import random
import re
from collections import defaultdict


def load_docs(docs_dir: str) -> dict[int, set[str]]:
    # читаем документы и собираем множество терминов по каждому doc_id
    docs: dict[int, set[str]] = {}
    for name in sorted(os.listdir(docs_dir)):
        if not name.endswith(".txt"):
            continue
        match = re.search(r"(\d+)", name)
        if not match:
            continue
        doc_id = int(match.group(1))
        with open(os.path.join(docs_dir, name), "r", encoding="utf-8") as f:
            docs[doc_id] = set(re.findall(r"[а-яё]+", f.read().lower()))
    return docs


def build_index(docs: dict[int, set[str]]) -> dict[str, set[int]]:
    # строим инвертированный индекс термин -> список документов
    index: dict[str, set[int]] = defaultdict(set)
    for doc_id, terms in docs.items():
        for term in terms:
            index[term].add(doc_id)
    return dict(index)


def save_index(index: dict[str, set[int]], path: str) -> None:
    # сохраняем индекс в алфавитном порядке
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for term in sorted(index):
            f.write(f"{term}\t{' '.join(map(str, sorted(index[term])))}\n")


def normalize_query(query: str) -> list[str]:
    # приводим запрос к токенам с поддержкой и/или/не
    q = re.sub(r"\bи\b", "&", query.lower())
    q = re.sub(r"\bили\b", "|", q)
    q = re.sub(r"\bне\b", "!", q)
    return re.findall(r"[а-яё]+|[()&|!]", q)


def eval_query(query: str, index: dict[str, set[int]], all_docs: set[int]) -> list[int]:
    # вычисляем булево выражение через два стека
    tokens = normalize_query(query)
    values: list[set[int]] = []
    ops: list[str] = []
    priority = {"!": 3, "&": 2, "|": 1}

    def apply_op() -> None:
        op = ops.pop()
        if op == "!":
            values.append(all_docs - values.pop())
            return
        right, left = values.pop(), values.pop()
        values.append(left & right if op == "&" else left | right)

    for token in tokens:
        if re.fullmatch(r"[а-яё]+", token):
            values.append(set(index.get(token, set())))
        elif token == "(":
            ops.append(token)
        elif token == ")":
            while ops and ops[-1] != "(":
                apply_op()
            if ops:
                ops.pop()
        else:
            while ops and ops[-1] != "(" and priority[ops[-1]] >= priority[token]:
                apply_op()
            ops.append(token)

    while ops:
        apply_op()
    return sorted(values[-1] if values else [])


def pick_words(docs: dict[int, set[str]], index: dict[str, set[int]], count: int = 3, min_len: int = 4) -> list[str]:
    # берём слова из реального документа, которые встречаются в 10-50% корпуса
    n = len(docs) or 1
    random.seed(42)
    for doc_id in sorted(docs):
        candidates = [t for t in docs[doc_id] if len(t) >= min_len and n * 0.1 <= len(index.get(t, set())) <= n * 0.5]
        if len(candidates) >= count:
            random.shuffle(candidates)
            return candidates[:count]
    return []


def run_examples(index: dict[str, set[int]], all_docs: set[int], words: tuple[str, str, str]) -> None:
    # запускаем 5 обязательных примеров с одинаковыми словами
    w1, w2, w3 = words
    examples = [
        f"{w1} & {w2} & {w3}",
        f"{w1} & {w2} & !{w3}",
        f"{w1} & {w2} | {w3}",
        f"{w1} & !{w2} | !{w3}",
        f"{w1} | {w2} | {w3}",
    ]
    print("примеры поиска:")
    for q in examples:
        print(f"{q} -> {eval_query(q, index, all_docs)}")


def main() -> None:
    # читаем аргументы запуска
    parser = argparse.ArgumentParser(description="инвертированный индекс и булев поиск")
    parser.add_argument("--docs", default=os.path.join("task2", "data", "docs_processed"), help="папка обработанных документов")
    parser.add_argument("--index", default=os.path.join("task3", "data", "inverted_index.txt"), help="файл для индекса")
    parser.add_argument("--query", default="", help="булев запрос для поиска")
    parser.add_argument("--words", nargs=3, default=None, help="три слова для 5 примеров (если не указаны — выбираются автоматически из индекса)")
    args = parser.parse_args()

    # строим и сохраняем индекс
    docs = load_docs(args.docs)
    index = build_index(docs)
    all_docs = set(docs)
    save_index(index, args.index)
    print(f"индекс сохранен: {os.path.abspath(args.index)}")
    print(f"терминов: {len(index)}, документов: {len(all_docs)}")

    # выбираем слова: из аргументов или автоматически из индекса
    words = [w.lower() for w in args.words] if args.words else pick_words(docs, index)
    print(f"слова для примеров: {words}")

    # печатаем результат для пользовательского запроса и примеров
    if args.query:
        print(f"запрос: {args.query} -> {eval_query(args.query, index, all_docs)}")
    run_examples(index, all_docs, tuple(words))


if __name__ == "__main__":
    main()
