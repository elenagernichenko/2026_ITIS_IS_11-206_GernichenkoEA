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


def compute_tf_idf(docs: dict[int, list[str]]) -> tuple[dict[tuple[int, str], float], dict[str, float], dict[str, int]]:
    # считаем tf, idf и df (частоту по документам)
    tf: dict[tuple[int, str], float] = {}
    df: dict[str, int] = defaultdict(int)
    for doc_id, tokens in docs.items():
        total = len(tokens) or 1
        counts = Counter(tokens)
        for term, count in counts.items():
            tf[(doc_id, term)] = count / total
            df[term] += 1
    n_docs = len(docs) or 1
    idf = {term: math.log(n_docs / freq) for term, freq in df.items()}
    return tf, idf, dict(df)


def top_terms(df: dict[str, int], n_docs: int, n: int) -> list[str]:
    # берём n самых частых терминов, исключая те, что встречаются во всех документах (idf=0)
    useful = {t: freq for t, freq in df.items() if freq < n_docs}
    return [t for t, _ in sorted(useful.items(), key=lambda x: -x[1])[:n]]


def save_matrix(path: str, data: dict[tuple[int, str], float], doc_ids: list[int], terms: list[str]) -> None:
    # сохраняем прямоугольную таблицу: строки — документы, столбцы — термины
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["doc_id"] + terms)
        for d in doc_ids:
            writer.writerow([f"doc_{d}"] + [f"{data.get((d, t), 0.0):.6f}" for t in terms])


def save_idf_row(path: str, idf: dict[str, float], terms: list[str]) -> None:
    # сохраняем idf одной строкой: столбцы — термины, строка — значения
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(terms)
        writer.writerow([f"{idf[t]:.6f}" for t in terms])


def print_matrix(title: str, data: dict[tuple[int, str], float], doc_ids: list[int], terms: list[str], n_docs: int = 8, n_terms: int = 8) -> None:
    # печатаем прямоугольный предпросмотр: строки — документы, столбцы — термины
    cols, rows = terms[:n_terms], doc_ids[:n_docs]
    header = f"{'doc_id':<10}" + "".join(f"{t:>14}" for t in cols)
    print(f"\n{title}")
    print(header)
    print("-" * len(header))
    for d in rows:
        line = f"{'doc_'+str(d):<10}" + "".join(f"{data.get((d, t), 0.0):>14.6f}" for t in cols)
        print(line)
    print(f"... всего {len(doc_ids)} документов × {len(terms)} терминов")


def print_idf_preview(idf: dict[str, float], terms: list[str], n: int = 8) -> None:
    # печатаем idf по выбранным терминам
    cols = terms[:n]
    header = "".join(f"{t:>14}" for t in cols)
    print(f"\nidf (первые {n} из {len(terms)} терминов)")
    print(header)
    print("-" * len(header))
    print("".join(f"{idf[t]:>14.6f}" for t in cols))


def main() -> None:
    # читаем аргументы
    parser = argparse.ArgumentParser(description="расчет tf, idf и tf-idf")
    parser.add_argument("--docs", default=os.path.join("task2", "data", "docs_processed"), help="папка с обработанными документами")
    parser.add_argument("--out", default=os.path.join("task4", "data"), help="папка для таблиц")
    parser.add_argument("--top-n", type=int, default=200, help="сколько самых частых терминов включить в таблицы")
    args = parser.parse_args()

    # считаем метрики
    os.makedirs(args.out, exist_ok=True)
    docs = load_docs(args.docs)
    tf, idf, df = compute_tf_idf(docs)
    doc_ids = sorted(docs)
    terms = top_terms(df, len(doc_ids), args.top_n)
    tf_idf = {(d, t): tf[(d, t)] * idf[t] for d in doc_ids for t in terms if (d, t) in tf}
    print(f"топ-{len(terms)} терминов из {len(idf)} (по частоте в документах)")

    # сохраняем прямоугольные csv
    tf_path = os.path.join(args.out, "tf.csv")
    idf_path = os.path.join(args.out, "idf.csv")
    tfidf_path = os.path.join(args.out, "tf_idf.csv")
    save_matrix(tf_path, tf, doc_ids, terms)
    save_idf_row(idf_path, idf, terms)
    save_matrix(tfidf_path, tf_idf, doc_ids, terms)

    # выводим прямоугольный предпросмотр
    print_matrix("tf (предпросмотр)", tf, doc_ids, terms)
    print_idf_preview(idf, terms)
    print_matrix("tf-idf (предпросмотр)", tf_idf, doc_ids, terms)
    print(f"\nсохранено: {os.path.abspath(tf_path)}")
    print(f"сохранено: {os.path.abspath(idf_path)}")
    print(f"сохранено: {os.path.abspath(tfidf_path)}")


if __name__ == "__main__":
    main()
