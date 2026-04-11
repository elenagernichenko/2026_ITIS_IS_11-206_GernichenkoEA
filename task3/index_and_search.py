from __future__ import annotations  # аннотации list[str] и т.п.

import argparse  # --docs, --index, --query, --words
import os  # чтение папки, запись inverted_index.txt
import random  # shuffle в pick_words; seed 42 для воспроизводимости
import re  # слова в документах и токены булева запроса
from collections import defaultdict  # индекс: новый ключ → пустое множество документов


def load_docs(docs_dir: str) -> dict[int, set[str]]:
    # зачем: прочитать корпус после задания 2 в память для индекса.
    # что делает: для каждого файла doc_XXXX.txt — множество уникальных слов документа.
    # вызывается: из main() в начале работы скрипта.
    docs: dict[int, set[str]] = {}  # пустой словарь результата
    for name in sorted(os.listdir(docs_dir)):  # обход файлов по имени
        if not name.endswith(".txt"):  # только текстовые отчёты task2
            continue
        match = re.search(r"(\d+)", name)  # вытащить число из doc_0042.txt
        if not match:  # странное имя — пропуск
            continue
        doc_id = int(match.group(1))  # целый номер документа
        with open(os.path.join(docs_dir, name), "r", encoding="utf-8") as f:
            docs[doc_id] = set(re.findall(r"[а-яё]+", f.read().lower()))  # уникальные слова в нижнем регистре
    return docs


def build_index(docs: dict[int, set[str]]) -> dict[str, set[int]]:
    # зачем: быстро отвечать «в каких документах есть слово».
    # что делает: переворачивает структуру doc→слово в слово→множество номеров документов.
    # вызывается: из main() сразу после load_docs().
    index: dict[str, set[int]] = defaultdict(set)  # для нового ключа сразу пустое множество
    for doc_id, terms in docs.items():  # по каждому документу
        for term in terms:  # по каждому слову в документе
            index[term].add(doc_id)  # добавляем номер документа к этому термину
    return dict(index)  # обычный dict вместо defaultdict для сериализации/печати


def save_index(index: dict[str, set[int]], path: str) -> None:
    # зачем: сохранить индекс на диск (по заданию — отсортированный по алфавиту).
    # что делает: построчно термин, таб, список id через пробел.
    # вызывается: из main() после build_index().
    os.makedirs(os.path.dirname(path), exist_ok=True)  # папка task3/data
    with open(path, "w", encoding="utf-8") as f:
        for term in sorted(index):  # алфавитный порядок терминов по заданию
            f.write(f"{term}\t{' '.join(map(str, sorted(index[term])))}\n")  # таб и отсортированные id


def normalize_query(query: str) -> list[str]:
    # зачем: привести русские «и/или/не» к символам и разбить запрос на элементы.
    # что делает: замены по границам слова + re.findall по словам и операторам.
    # вызывается: в начале eval_query().
    q = re.sub(r"\bи\b", "&", query.lower())  # русское «и» как логическое И
    q = re.sub(r"\bили\b", "|", q)  # «или» как ИЛИ
    q = re.sub(r"\bне\b", "!", q)  # «не» как отрицание
    return re.findall(r"[а-яё]+|[()&|!]", q)  # слова или одиночные символы операторов/скобок


def eval_query(query: str, index: dict[str, set[int]], all_docs: set[int]) -> list[int]:
    # зачем: выполнить булев поиск и вернуть список номеров подходящих документов.
    # что делает: два стека (множества и операторы), приоритеты ! & |, скобки.
    # вызывается: из main() для --query и из run_examples() для пяти примеров.
    tokens = normalize_query(query)  # разобрали запрос на токены
    values: list[set[int]] = []  # стек множеств документов (результаты подвыражений)
    ops: list[str] = []  # стек операторов и скобок
    priority = {"!": 3, "&": 2, "|": 1}  # приоритет: сначала !, потом &, потом |

    def apply_op() -> None:
        # зачем: применить один оператор из стека к верхним множествам.
        # что делает: ! — дополнение; & и | — пересечение или объединение множеств doc_id.
        # вызывается: из цикла по токенам eval_query и в конце, пока ops не пуст.
        op = ops.pop()  # взять верхний оператор
        if op == "!":  # отрицание: все документы минус множество по слову
            values.append(all_docs - values.pop())
            return
        right, left = values.pop(), values.pop()  # бинарная операция: два верхних множества
        values.append(left & right if op == "&" else left | right)  # И или ИЛИ по множествам

    for token in tokens:  # слева направо по токенам
        if re.fullmatch(r"[а-яё]+", token):  # это слово — подставляем множество документов из индекса
            values.append(set(index.get(token, set())))  # нет в индексе → пустое множество
        elif token == "(":  # открывающая скобка в стек операторов
            ops.append(token)
        elif token == ")":  # закрытие: вычисляем до открывающей
            while ops and ops[-1] != "(":
                apply_op()
            if ops:
                ops.pop()  # снять саму «(»
        else:  # оператор &, |, !
            while ops and ops[-1] != "(" and priority[ops[-1]] >= priority[token]:  # сначала более приоритетные
                apply_op()
            ops.append(token)  # положить текущий оператор

    while ops:  # добить оставшиеся операции
        apply_op()
    return sorted(values[-1] if values else [])  # итог — отсортированный список номеров документов


def pick_words(docs: dict[int, set[str]], index: dict[str, set[int]], count: int = 3, min_len: int = 4) -> list[str]:
    # зачем: подобрать три слова для демонстрации, которые точно встречаются вместе в одном документе.
    # что делает: ищет документ с подходящими по df словами, перемешивает и берёт count штук.
    # вызывается: из main(), если пользователь не передал --words.
    n = len(docs) or 1  # число документов (делитель, защита от нуля)
    random.seed(42)  # фиксированный порядок при shuffle — воспроизводимый пример
    for doc_id in sorted(docs):  # идём по документам по порядку номеров
        candidates = [t for t in docs[doc_id] if len(t) >= min_len and n * 0.1 <= len(index.get(t, set())) <= n * 0.5]
        if len(candidates) >= count:  # в этом документе набралось достаточно «хороших» слов
            random.shuffle(candidates)  # случайный выбор среди подходящих
            return candidates[:count]  # ровно три слова
    return []  # не нашли — пустой список (на практике с корпусом не случается)


def run_examples(
    index: dict[str, set[int]], all_docs: set[int], words: tuple[str, str, str], lines_out: list[str] | None = None
) -> None:
    # зачем: пять обязательных булевых запросов; дублируем вывод в lines_out для записи в файл.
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
        s = f"{q} -> {eval_query(q, index, all_docs)}"
        print(s)
        if lines_out is not None:
            lines_out.append(s)


def main() -> None:
    # зачем: собрать индекс, сохранить файл, выполнить запросы и примеры.
    # что делает: цепочка load_docs → build_index → save_index → слова → eval/run_examples.
    # вызывается: из if __name__ == "__main__".
    parser = argparse.ArgumentParser(description="инвертированный индекс и булев поиск")
    parser.add_argument("--docs", default=os.path.join("task2", "data", "docs_processed"), help="папка обработанных документов")
    parser.add_argument("--index", default=os.path.join("task3", "data", "inverted_index.txt"), help="файл для индекса")
    parser.add_argument("--query", default="", help="булев запрос для поиска")
    parser.add_argument("--words", nargs=3, default=None, help="три слова для 5 примеров (если не указаны — выбираются автоматически из индекса)")
    args = parser.parse_args()

    docs = load_docs(args.docs)  # прочитать корпус
    index = build_index(docs)  # построить индекс в памяти
    all_docs = set(docs)  # множество всех номеров — нужно для операции НЕ
    save_index(index, args.index)  # сохранить на диск
    print(f"индекс сохранен: {os.path.abspath(args.index)}")
    print(f"терминов: {len(index)}, документов: {len(all_docs)}")

    words = [w.lower() for w in args.words] if args.words else pick_words(docs, index)  # ручной или автоматический набор
    print(f"слова для примеров: {words}")

    out_lines: list[str] = []
    if args.query:
        s = f"запрос: {args.query} -> {eval_query(args.query, index, all_docs)}"
        print(s)
        out_lines.append(s)
    run_examples(index, all_docs, tuple(words), out_lines)
    results_path = os.path.join(os.path.dirname(args.index), "boolean_results.txt")
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as rf:
        rf.write("\n".join(out_lines) + "\n")
    print(f"результаты булева поиска: {os.path.abspath(results_path)}")


if __name__ == "__main__":
    main()
