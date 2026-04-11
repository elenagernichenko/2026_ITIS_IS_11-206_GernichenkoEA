from __future__ import annotations  # совместимость аннотаций типов

import argparse  # аргументы командной строки
import csv  # сохранение results.csv
import math  # sqrt, log
import os  # пути к файлам
import re  # номер документа из имени файла, токены
from collections import Counter, defaultdict  # частоты слов и df


def load_docs(docs_dir: str) -> dict[int, list[str]]:
    # зачем: те же данные, что для tf-idf в задании 4 — список слов с повторами.
    # что делает: читает task2/data/docs_processed и строит doc_id → список токенов.
    # вызывается: из main() перед build_index().
    docs: dict[int, list[str]] = {}
    for name in sorted(os.listdir(docs_dir)):  # стабильный порядок файлов
        if not name.endswith(".txt"):  # только обработанные тексты task2
            continue
        doc_id = int(re.search(r"(\d+)", name).group(1))  # doc_0007 → 7
        with open(os.path.join(docs_dir, name), "r", encoding="utf-8") as f:
            docs[doc_id] = re.findall(r"[а-яё]+", f.read().lower())  # все вхождения слов по порядку
    return docs


def build_index(docs: dict[int, list[str]]) -> tuple[dict[int, dict[str, float]], dict[str, float], dict[int, float]]:
    # зачем: иметь веса слов по всему корпусу и «профиль» каждого документа для сравнения с запросом.
    # что делает: tf, idf, затем для каждого doc вектор tf-idf и норма (длина) для косинуса.
    # вызывается: из main() один раз после load_docs().
    df: dict[str, int] = defaultdict(int)  # сколько документов содержат термин
    tf_per_doc: dict[int, dict[str, float]] = {}  # doc_id → слово → tf в этом документе
    for doc_id, tokens in docs.items():
        total = len(tokens) or 1
        counts = Counter(tokens)  # частоты внутри документа
        tf_per_doc[doc_id] = {t: c / total for t, c in counts.items()}  # нормированные частоты
        for t in counts:
            df[t] += 1  # термин встретился в очередном документе

    n = len(docs) or 1
    idf = {t: math.log(n / freq) for t, freq in df.items()}  # обратная «редкость» слова в коллекции

    vectors: dict[int, dict[str, float]] = {}  # doc_id → разреженный вектор tf-idf (только ненулевые координаты)
    norms: dict[int, float] = {}  # длина вектора √(сумма квадратов весов) — для косинуса
    for doc_id, tf in tf_per_doc.items():
        vec = {t: w * idf[t] for t, w in tf.items() if idf[t] > 0}  # вес = tf * idf; idf=0 отбрасываем
        vectors[doc_id] = vec
        norms[doc_id] = math.sqrt(sum(w * w for w in vec.values())) or 1.0  # защита от деления на 0
    return vectors, idf, norms


def query_vector(query: str, idf: dict[str, float]) -> tuple[dict[str, float], float]:
    # зачем: представить строку запроса теми же весами, что и документы.
    # что делает: tf по словам запроса × idf из корпуса, плюс норма вектора запроса.
    # вызывается: из search() в начале ранжирования.
    terms = query.lower().split()  # слова запроса по пробелам; можно улучшить токенизацию
    counts = Counter(terms)  # если слово дважды в запросе — учитываем
    total = len(terms) or 1
    vec = {t: (c / total) * idf[t] for t, c in counts.items() if idf.get(t, 0.0) > 0}  # только слова из словаря корпуса
    norm = math.sqrt(sum(w * w for w in vec.values()))  # длина вектора запроса
    return vec, norm


def search(query: str, idf: dict[str, float], vectors: dict[int, dict[str, float]], norms: dict[int, float], top_k: int) -> list[tuple[int, float]]:
    # зачем: выдать top_k самых похожих на запрос документов с числом сходства.
    # что делает: косинус между вектором запроса и каждым документом, сортировка по убыванию score.
    # вызывается: из main() для --query и из run_examples() для семи запросов.
    q_vec, q_norm = query_vector(query, idf)
    if not q_vec or q_norm == 0:  # запрос пустой или все слова неизвестны корпусу
        return []
    scores: list[tuple[int, float]] = []
    for doc_id, d_vec in vectors.items():
        dot = sum(q_vec.get(t, 0.0) * d_vec.get(t, 0.0) for t in q_vec)  # скалярное произведение только по осям запроса
        if dot > 0:  # нет пересечения по терминам — пропускаем
            scores.append((doc_id, dot / (q_norm * norms[doc_id])))  # косинус = dot / (||q|| ||d||)
    return sorted(scores, key=lambda x: (-x[1], x[0]))[:top_k]  # лучшие top_k, при равенстве — меньший номер doc


def format_table(queries: list[str], results: dict[str, list[tuple[int, float]]], top_k: int) -> str:
    # зачем: показать результаты в консоли в читаемом виде.
    # что делает: собирает многострочную строку: ранг и пары (doc, similarity) по каждому запросу.
    # вызывается: из run_examples() (возврат) и из main() при наличии --query.
    dw, sw = 8, 10  # ширины колонок под номер и число
    header = f"{'#':<4}" + "".join(f"  {q + ' doc':<{dw}}{q + ' sim':>{sw}}" for q in queries)
    lines = [header, "-" * len(header)]
    for i in range(top_k):
        row = f"{i+1:<4}"
        for q in queries:
            if i < len(results[q]):
                d, s = results[q][i]
                row += f"  {d:<{dw}}{s:>{sw}.6f}"
            else:
                row += f"  {'':.<{dw}}{'':>{sw}}"  # пустые ячейки если документов меньше top_k
        lines.append(row)
    return "\n".join(lines)


def save_csv(queries: list[str], results: dict[str, list[tuple[int, float]]], top_k: int, path: str) -> None:
    # зачем: сохранить выдачу в файл для отчёта или excel.
    # что делает: строки — ранги 1..top_k, столбцы — пары «документ / сходство» на каждый запрос.
    # вызывается: из run_examples() после расчёта results.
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
    # зачем: выполнить семь обязательных комбинаций из методички и сохранить сводную таблицу.
    # что делает: строит список запросов, для каждого search(), save_csv(), возвращает format_table.
    # вызывается: из main() всегда (после опционального вывода для --query).
    w1, w2, w3 = words
    queries = [w1, w2, w3, f"{w1} {w2}", f"{w1} {w3}", f"{w2} {w3}", f"{w1} {w2} {w3}"]
    results = {q: search(q, idf, vectors, norms, top_k) for q in queries}
    save_csv(queries, results, top_k, out_path)
    return format_table(queries, results, top_k)


def main() -> None:
    # зачем: запуск векторного поиска из командной строки.
    # что делает: загрузка корпуса, build_index, при желании один запрос, затем run_examples и печать.
    # вызывается: из if __name__ == "__main__".
    parser = argparse.ArgumentParser(description="векторный поиск по tf-idf")
    parser.add_argument("--docs", default=os.path.join("task2", "data", "docs_processed"), help="папка обработанных документов")
    parser.add_argument("--query", default="", help="поисковый запрос")
    parser.add_argument("--words", nargs=3, default=["луна", "княгиня", "учитель"], help="три слова для примеров")
    parser.add_argument("--top", type=int, default=10, help="сколько документов выводить")
    parser.add_argument("--out", default=os.path.join("task5", "data", "results.csv"), help="файл для сохранения таблицы")
    args = parser.parse_args()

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
