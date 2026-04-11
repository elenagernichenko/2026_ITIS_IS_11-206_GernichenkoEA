from __future__ import annotations  # аннотации типов

import argparse  # аргументы --docs, --out
import csv  # вывод tf.csv, idf.csv, tf_idf.csv
import math  # ln для idf
import os  # каталоги и пути
import re  # номер doc из имени файла, список слов
from collections import Counter, defaultdict  # Counter — частоты в документе; defaultdict — удобный df


def load_docs(docs_dir: str) -> dict[int, list[str]]:
    # зачем: загрузить лемматизированный корпус для подсчёта частот.
    # что делает: как в task5 — список всех вхождений слов по порядку в каждом файле.
    # вызывается: из main() первым шагом.
    docs: dict[int, list[str]] = {}
    for name in sorted(os.listdir(docs_dir)):
        if not name.endswith(".txt"):
            continue
        doc_id = int(re.search(r"(\d+)", name).group(1))  # номер из имени
        with open(os.path.join(docs_dir, name), "r", encoding="utf-8") as f:
            docs[doc_id] = re.findall(r"[а-яё]+", f.read().lower())  # список слов
    return docs


def compute_tf_idf(docs: dict[int, list[str]]) -> tuple[dict[tuple[int, str], float], dict[str, float], dict[str, int]]:
    # зачем: получить все числа для таблиц tf, idf и производной tf-idf.
    # что делает: по документам считает tf и df, затем idf = ln(N/df) для каждого термина.
    # вызывается: из main() сразу после load_docs().
    tf: dict[tuple[int, str], float] = {}  # ключ (номер документа, слово) → tf
    df: dict[str, int] = defaultdict(int)  # слово → число документов, где оно встречалось
    for doc_id, tokens in docs.items():
        total = len(tokens) or 1  # делитель для tf; если документ пустой, не делим на 0
        counts = Counter(tokens)  # сколько раз каждое слово в этом документе
        for term, count in counts.items():
            tf[(doc_id, term)] = count / total  # tf = вхождения / длина документа в словах
            df[term] += 1  # слово встретилось ещё в одном документе
    n_docs = len(docs) or 1  # всего документов в корпусе
    idf = {term: math.log(n_docs / freq) for term, freq in df.items()}  # idf = ln(N/df); слово везде → df=N → log(1)=0
    return tf, idf, dict(df)


def save_matrix(path: str, data: dict[tuple[int, str], float], doc_ids: list[int], terms: list[str]) -> None:
    # зачем: записать tf или tf-idf в виде таблицы «документы × термины».
    # что делает: csv с заголовком терминов и строками doc_N с округлением до 6 знаков.
    # вызывается: из main() для tf.csv и tf_idf.csv.
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)  # корректные кавычки и запятые в csv
        writer.writerow(["doc_id"] + terms)  # заголовок: имя строки + все термины
        for d in doc_ids:  # каждая строка — один документ
            writer.writerow([f"doc_{d}"] + [f"{data.get((d, t), 0.0):.6f}" for t in terms])  # 0 если слова в документе не было


def save_idf_row(path: str, idf: dict[str, float], terms: list[str]) -> None:
    # зачем: сохранить idf в компактном виде под теми же столбцами, что и матрицы.
    # что делает: первая строка — имена терминов, вторая — их idf.
    # вызывается: из main() для idf.csv.
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(terms)  # первая строка — имена терминов
        writer.writerow([f"{idf[t]:.6f}" for t in terms])  # вторая — idf для каждого


def print_matrix(title: str, data: dict[tuple[int, str], float], doc_ids: list[int], terms: list[str], n_docs: int = 8, n_terms: int = 8) -> None:
    # зачем: не выводить в консоль гигантскую матрицу целиком.
    # что делает: печатает уголок n_docs×n_terms с подписью и чертой-разделителем.
    # вызывается: из main() для предпросмотра tf и tf-idf.
    cols, rows = terms[:n_terms], doc_ids[:n_docs]  # только уголок таблицы
    header = f"{'doc_id':<10}" + "".join(f"{t:>14}" for t in cols)  # выравнивание столбцов
    print(f"\n{title}")
    print(header)
    print("-" * len(header))
    for d in rows:
        line = f"{'doc_'+str(d):<10}" + "".join(f"{data.get((d, t), 0.0):>14.6f}" for t in cols)
        print(line)
    print(f"... всего {len(doc_ids)} документов × {len(terms)} терминов")


def print_idf_preview(idf: dict[str, float], terms: list[str], n: int = 8) -> None:
    # зачем: быстро увидеть idf по нескольким терминам в терминале.
    # что делает: печатает заголовок из n терминов и одну строку значений.
    # вызывается: из main() между двумя print_matrix.
    cols = terms[:n]
    header = "".join(f"{t:>14}" for t in cols)
    print(f"\nidf (первые {n} из {len(terms)} терминов)")
    print(header)
    print("-" * len(header))
    print("".join(f"{idf[t]:>14.6f}" for t in cols))


def main() -> None:
    # зачем: полный прогон расчёта и сохранения таблиц задания 4.
    # что делает: загрузка → метрики → отбор терминов → три csv → предпросмотр в консоль.
    # вызывается: из if __name__ == "__main__".
    parser = argparse.ArgumentParser(description="расчет tf, idf и tf-idf")
    parser.add_argument("--docs", default=os.path.join("task2", "data", "docs_processed"), help="папка с обработанными документами")
    parser.add_argument("--out", default=os.path.join("task4", "data"), help="папка для таблиц")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    docs = load_docs(args.docs)
    tf, idf, df = compute_tf_idf(docs)
    doc_ids = sorted(docs)  # порядок строк в матрице
    # все термины, кроме встречающихся в каждом документе (у них idf=0, в таблице бессмысленны)
    terms = [t for t, _ in sorted(((t, f) for t, f in df.items() if f < len(doc_ids)), key=lambda x: -x[1])]
    # tf-idf только там, где tf определён; иначе произведение 0
    tf_idf = {(d, t): tf[(d, t)] * idf[t] for d in doc_ids for t in terms if (d, t) in tf}
    print(f"терминов: {len(terms)} из {len(idf)} (исключены встречающиеся во всех документах)")

    tf_path = os.path.join(args.out, "tf.csv")
    idf_path = os.path.join(args.out, "idf.csv")
    tfidf_path = os.path.join(args.out, "tf_idf.csv")
    save_matrix(tf_path, tf, doc_ids, terms)
    save_idf_row(idf_path, idf, terms)
    save_matrix(tfidf_path, tf_idf, doc_ids, terms)

    print_matrix("tf (предпросмотр)", tf, doc_ids, terms)
    print_idf_preview(idf, terms)
    print_matrix("tf-idf (предпросмотр)", tf_idf, doc_ids, terms)
    print(f"\nсохранено: {os.path.abspath(tf_path)}")
    print(f"сохранено: {os.path.abspath(idf_path)}")
    print(f"сохранено: {os.path.abspath(tfidf_path)}")


if __name__ == "__main__":
    main()
