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


def compute_tf_idf(docs: dict[int, list[str]]) -> tuple[dict[tuple[int, str], float], dict[str, float], dict[tuple[int, str], float]]:
    # считаем tf и частоты документов для idf
    tf: dict[tuple[int, str], float] = {}
    df: dict[str, int] = defaultdict(int)
    for doc_id, tokens in docs.items():
        total = len(tokens) or 1
        counts = Counter(tokens)
        for term, count in counts.items():
            tf[(doc_id, term)] = count / total
            df[term] += 1

    # считаем idf и tf-idf
    n_docs = len(docs) or 1
    idf = {term: math.log(n_docs / freq) for term, freq in df.items()}
    tf_idf = {(doc_id, term): tf[(doc_id, term)] * idf[term] for doc_id, terms in docs.items() for term in set(terms)}
    return tf, idf, tf_idf


def save_tf(path: str, tf: dict[tuple[int, str], float]) -> None:
    # сохраняем таблицу tf
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["doc_id", "term", "tf"])
        for (doc_id, term), value in sorted(tf.items(), key=lambda x: (x[0][0], x[0][1])):
            writer.writerow([doc_id, term, f"{value:.6f}"])


def save_idf(path: str, idf: dict[str, float]) -> None:
    # сохраняем таблицу idf
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["term", "idf"])
        for term in sorted(idf):
            writer.writerow([term, f"{idf[term]:.6f}"])


def save_tfidf(path: str, tf_idf: dict[tuple[int, str], float]) -> None:
    # сохраняем таблицу tf-idf
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["doc_id", "term", "tf_idf"])
        for (doc_id, term), value in sorted(tf_idf.items(), key=lambda x: (x[0][0], x[0][1])):
            writer.writerow([doc_id, term, f"{value:.6f}"])


def print_preview(title: str, rows: list[list[str]], width: list[int]) -> None:
    # печатаем компактную таблицу в консоль
    print(f"\n{title}")
    for row in rows:
        print(" | ".join(cell.ljust(width[i]) for i, cell in enumerate(row)))


def main() -> None:
    # читаем аргументы
    parser = argparse.ArgumentParser(description="расчет tf, idf и tf-idf")
    parser.add_argument("--docs", default=os.path.join("task2", "data", "docs_processed"), help="папка с обработанными документами")
    parser.add_argument("--out", default=os.path.join("task4", "data"), help="папка для таблиц")
    args = parser.parse_args()

    # считаем метрики и сохраняем csv
    os.makedirs(args.out, exist_ok=True)
    docs = load_docs(args.docs)
    tf, idf, tf_idf = compute_tf_idf(docs)
    tf_path = os.path.join(args.out, "tf.csv")
    idf_path = os.path.join(args.out, "idf.csv")
    tfidf_path = os.path.join(args.out, "tf_idf.csv")
    save_tf(tf_path, tf)
    save_idf(idf_path, idf)
    save_tfidf(tfidf_path, tf_idf)

    # выводим удобный предпросмотр таблиц
    tf_rows = [["doc_id", "term", "tf"]] + [[str(d), t, f"{v:.6f}"] for (d, t), v in sorted(tf.items(), key=lambda x: (x[0][0], x[0][1]))[:10]]
    idf_rows = [["term", "idf"]] + [[t, f"{idf[t]:.6f}"] for t in sorted(idf)[:10]]
    tfidf_rows = [["doc_id", "term", "tf_idf"]] + [[str(d), t, f"{v:.6f}"] for (d, t), v in sorted(tf_idf.items(), key=lambda x: (x[0][0], x[0][1]))[:10]]
    print_preview("tf (первые 10 строк)", tf_rows, [8, 20, 10])
    print_preview("idf (первые 10 строк)", idf_rows, [20, 10])
    print_preview("tf-idf (первые 10 строк)", tfidf_rows, [8, 20, 10])
    print(f"\nсохранено: {os.path.abspath(tf_path)}")
    print(f"сохранено: {os.path.abspath(idf_path)}")
    print(f"сохранено: {os.path.abspath(tfidf_path)}")


if __name__ == "__main__":
    main()
