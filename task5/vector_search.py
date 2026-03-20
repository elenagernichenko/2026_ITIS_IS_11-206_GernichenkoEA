from __future__ import annotations

import argparse
import csv
import math
from collections import Counter, defaultdict


def load_idf(path: str) -> dict[str, float]:
    # читаем таблицу idf из task4/data/idf.csv
    # формула idf уже посчитана в задании 4: idf(term) = ln(N / df(term))
    # здесь просто получаем словарь term -> idf, который нужен для вектора запроса
    with open(path, "r", encoding="utf-8") as f:
        return {row["term"]: float(row["idf"]) for row in csv.DictReader(f)}


def load_doc_vectors(path: str) -> tuple[dict[int, dict[str, float]], dict[int, float]]:
    # читаем готовые tf-idf веса документов из task4/data/tf_idf.csv
    # после чтения считаем длину каждого вектора: ||d|| = sqrt(sum(w_i^2))
    # эта длина нужна в знаменателе формулы косинусной близости
    vectors: dict[int, dict[str, float]] = defaultdict(dict)
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            doc_id, term, weight = int(row["doc_id"]), row["term"], float(row["tf_idf"])
            vectors[doc_id][term] = weight
    norms = {doc_id: math.sqrt(sum(w * w for w in terms.values())) for doc_id, terms in vectors.items()}
    return dict(vectors), norms


def query_vector(query: str, idf: dict[str, float]) -> tuple[dict[str, float], float]:
    # строим tf-idf вектор запроса по тем же правилам, что и для документов
    # tf(term, q) = count(term) / |q|, затем w(term, q) = tf(term, q) * idf(term)
    # термины без idf (нет в коллекции) не учитываем, чтобы не шуметь в выдаче
    terms = query.lower().split()
    counts = Counter(terms)
    total = len(terms) or 1
    vec = {t: (c / total) * idf.get(t, 0.0) for t, c in counts.items() if idf.get(t, 0.0) > 0}
    norm = math.sqrt(sum(w * w for w in vec.values()))
    return vec, norm


def search(query: str, idf: dict[str, float], vectors: dict[int, dict[str, float]], doc_norms: dict[int, float], top_k: int) -> list[tuple[int, float]]:
    # считаем косинусную релевантность:
    # score(q, d) = (q · d) / (||q|| * ||d||)
    # q · d — скалярное произведение по общим терминам запроса и документа
    # чем больше score, тем документ релевантнее запросу
    q_vec, q_norm = query_vector(query, idf)
    if not q_vec or q_norm == 0:
        return []
    scores: list[tuple[int, float]] = []
    for doc_id, d_vec in vectors.items():
        dot = sum(q_vec.get(t, 0.0) * d_vec.get(t, 0.0) for t in q_vec)
        denom = q_norm * doc_norms.get(doc_id, 0.0)
        if denom > 0 and dot > 0:
            scores.append((doc_id, dot / denom))
    return sorted(scores, key=lambda x: (-x[1], x[0]))[:top_k]


def run_examples(words: tuple[str, str, str], idf: dict[str, float], vectors: dict[int, dict[str, float]], doc_norms: dict[int, float], top_k: int) -> None:
    # запускаем 7 обязательных комбинаций запросов из задания
    # выводим пары doc_id:score, где score округлен до 6 знаков
    w1, w2, w3 = words
    queries = [w1, w2, w3, f"{w1} {w2}", f"{w1} {w3}", f"{w2} {w3}", f"{w1} {w2} {w3}"]
    print("примеры поиска:")
    for q in queries:
        result = ", ".join(f"{doc}:{score:.6f}" for doc, score in search(q, idf, vectors, doc_norms, top_k))
        print(f"{q} -> [{result}]")


def main() -> None:
    # читаем аргументы запуска:
    # --idf и --tfidf берутся из результатов задания 4
    # --query позволяет проверить любой одиночный запрос
    # --words задает 3 слова для обязательных примеров
    parser = argparse.ArgumentParser(description="векторный поиск по tf-idf")
    parser.add_argument("--idf", default="task4/data/idf.csv", help="файл idf")
    parser.add_argument("--tfidf", default="task4/data/tf_idf.csv", help="файл tf-idf")
    parser.add_argument("--query", default="", help="поисковый запрос")
    parser.add_argument("--words", nargs=3, default=["человек", "жизнь", "бог"], help="три слова для примеров")
    parser.add_argument("--top", type=int, default=10, help="сколько документов выводить")
    args = parser.parse_args()

    # загружаем данные, считаем выдачу для пользовательского запроса и печатаем 7 примеров
    idf = load_idf(args.idf)
    vectors, doc_norms = load_doc_vectors(args.tfidf)
    if args.query:
        result = ", ".join(f"{doc}:{score:.6f}" for doc, score in search(args.query, idf, vectors, doc_norms, args.top))
        print(f"запрос: {args.query} -> [{result}]")
    run_examples(tuple(w.lower() for w in args.words), idf, vectors, doc_norms, args.top)


if __name__ == "__main__":
    main()
