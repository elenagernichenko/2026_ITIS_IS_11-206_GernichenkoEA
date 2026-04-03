from __future__ import annotations

import argparse
import csv
import math
import os
import re
from collections import Counter, defaultdict


def load_docs(docs_dir: str) -> dict[int, list[str]]:
    # читаем обработанные документы и достаем токены
    docs: dict[int, list[str]] = {}
    for name in sorted(os.listdir(docs_dir)):
        if not name.endswith(".txt"):
            continue
        doc_id = int(re.search(r"(\d+)", name).group(1))
        with open(os.path.join(docs_dir, name), "r", encoding="utf-8") as f:
            docs[doc_id] = re.findall(r"[а-яё]+", f.read().lower())
    return docs


def build_index(docs: dict[int, list[str]]) -> tuple[dict[int, dict[str, float]], dict[str, float], dict[int, float]]:
    # строим tf-idf векторы документов и idf словарь
    df: dict[str, int] = defaultdict(int)
    tf_per_doc: dict[int, dict[str, float]] = {}
    for doc_id, tokens in docs.items():
        total = len(tokens) or 1
        counts = Counter(tokens)
        tf_per_doc[doc_id] = {t: c / total for t, c in counts.items()}
        for t in counts:
            df[t] += 1

    n = len(docs) or 1
    idf = {t: math.log(n / freq) for t, freq in df.items()}

    # tf-idf вектор каждого документа и его норма
    vectors: dict[int, dict[str, float]] = {}
    norms: dict[int, float] = {}
    for doc_id, tf in tf_per_doc.items():
        vec = {t: w * idf[t] for t, w in tf.items() if idf[t] > 0}
        vectors[doc_id] = vec
        norms[doc_id] = math.sqrt(sum(w * w for w in vec.values())) or 1.0
    return vectors, idf, norms


def query_vector(query: str, idf: dict[str, float]) -> tuple[dict[str, float], float]:
    # строим tf-idf вектор запроса
    # tf(term, q) = count(term) / |q|, затем w = tf * idf
    terms = query.lower().split()
    counts = Counter(terms)
    total = len(terms) or 1
    vec = {t: (c / total) * idf[t] for t, c in counts.items() if idf.get(t, 0.0) > 0}
    norm = math.sqrt(sum(w * w for w in vec.values()))
    return vec, norm


def search(query: str, idf: dict[str, float], vectors: dict[int, dict[str, float]], norms: dict[int, float], top_k: int) -> list[tuple[int, float]]:
    # косинусная релевантность: score(q, d) = (q · d) / (||q|| * ||d||)
    q_vec, q_norm = query_vector(query, idf)
    if not q_vec or q_norm == 0:
        return []
    scores: list[tuple[int, float]] = []
    for doc_id, d_vec in vectors.items():
        dot = sum(q_vec.get(t, 0.0) * d_vec.get(t, 0.0) for t in q_vec)
        if dot > 0:
            scores.append((doc_id, dot / (q_norm * norms[doc_id])))
    return sorted(scores, key=lambda x: (-x[1], x[0]))[:top_k]


def format_table(queries: list[str], results: dict[str, list[tuple[int, float]]], top_k: int) -> str:
    # сводная таблица: строки — позиции, для каждого запроса два столбца (документ, сходство)
    dw, sw = 8, 10
    header = f"{'#':<4}" + "".join(f"  {q + ' doc':<{dw}}{q + ' sim':>{sw}}" for q in queries)
    lines = [header, "-" * len(header)]
    for i in range(top_k):
        row = f"{i+1:<4}"
        for q in queries:
            if i < len(results[q]):
                d, s = results[q][i]
                row += f"  {d:<{dw}}{s:>{sw}.6f}"
            else:
                row += f"  {'':.<{dw}}{'':>{sw}}"
        lines.append(row)
    return "\n".join(lines)


def save_csv(queries: list[str], results: dict[str, list[tuple[int, float]]], top_k: int, path: str) -> None:
    # csv: строки — позиции, для каждого запроса пара столбцов (документ, сходство)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        header = ["#"]
        for q in queries:
            header += [f"{q} документ", f"{q} сходство"]
        writer.writerow(header)
        for i in range(top_k):
            row = [i + 1]
            for q in queries:
                if i < len(results[q]):
                    d, s = results[q][i]
                    row += [d, f"{s:.6f}"]
                else:
                    row += ["", ""]
            writer.writerow(row)


def run_examples(words: tuple[str, str, str], idf: dict[str, float], vectors: dict[int, dict[str, float]], norms: dict[int, float], top_k: int, out_path: str) -> str:
    # запускаем 7 обязательных комбинаций запросов и сохраняем csv
    w1, w2, w3 = words
    queries = [w1, w2, w3, f"{w1} {w2}", f"{w1} {w3}", f"{w2} {w3}", f"{w1} {w2} {w3}"]
    results = {q: search(q, idf, vectors, norms, top_k) for q in queries}
    save_csv(queries, results, top_k, out_path)
    return format_table(queries, results, top_k)


def main() -> None:
    # читаем аргументы
    parser = argparse.ArgumentParser(description="векторный поиск по tf-idf")
    parser.add_argument("--docs", default=os.path.join("task2", "data", "docs_processed"), help="папка обработанных документов")
    parser.add_argument("--query", default="", help="поисковый запрос")
    parser.add_argument("--words", nargs=3, default=["луна", "княгиня", "учитель"], help="три слова для примеров")
    parser.add_argument("--top", type=int, default=10, help="сколько документов выводить")
    parser.add_argument("--out", default=os.path.join("task5", "data", "results.csv"), help="файл для сохранения таблицы")
    args = parser.parse_args()

    # строим индекс из обработанных документов
    docs = load_docs(args.docs)
    vectors, idf, norms = build_index(docs)
    print(f"загружено: {len(docs)} документов, {len(idf)} терминов")

    words = tuple(w.lower() for w in args.words)
    if args.query:
        queries = [args.query]
        results = {args.query: search(args.query, idf, vectors, norms, args.top)}
        print(f"\n{format_table(queries, results, args.top)}")
    table = run_examples(words, idf, vectors, norms, args.top, args.out)
    print(f"\n{table}")
    print(f"\nсохранено: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
